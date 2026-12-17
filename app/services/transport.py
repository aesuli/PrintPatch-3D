"""Road and railway geometry: carriageways, tapers, junctions, sidewalks, platforms."""
from __future__ import annotations

import math

import trimesh

from .features import (_is_crossing, _railway_omission_reason, _railway_width_m,
                       _road_vertical_kind, _road_width_m, _sidewalk_tag_sides)
from .geo import BBoxMetrics, _geometry_to_lonlat, _geometry_to_metric, lonlat_to_m
from .measurements import parse_osm_gauge, parse_osm_length
from .parts import _feature_geometry, _feature_tags, PART_COLORS
from .scene import Scene, SceneFeature
from .solids import _build_terrain_profiled_prism
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS


def _road_network_node_widths(
    scene: Scene,
    defaults: MeshSettings | None = None,
) -> dict[tuple[float, float], float]:
    """Return the widest connected road width at every mapped line vertex."""
    from shapely.geometry import LineString, MultiLineString, shape

    widths: dict[tuple[float, float], float] = {}
    for feature in scene.features:
        tags = feature.tags
        if feature.rule.family != "road" or not tags.get("highway"):
            continue
        try:
            geometry = shape(feature.geometry)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        lines = (
            [geometry]
            if isinstance(geometry, LineString)
            else list(geometry.geoms)
            if isinstance(geometry, MultiLineString)
            else []
        )
        width = _road_width_m(tags, defaults)
        for line in lines:
            for coordinate in line.coords:
                key = tuple(round(float(value), 10) for value in coordinate[:2])
                widths[key] = max(widths.get(key, 0.0), width)
    return widths


def _road_network_node_degrees(
    scene: Scene,
) -> dict[tuple[float, float], int]:
    """Count the road way ends meeting at every mapped vertex.

    A way passing through a vertex counts twice, a way ending there once:
    1 is a dead end, 2 a road going on, 3 or more a junction.
    """
    from shapely.geometry import LineString, MultiLineString, shape

    degrees: dict[tuple[float, float], int] = {}
    for feature in scene.features:
        tags = feature.tags
        if (
            feature.rule.family != "road"
            or not tags.get("highway")
            or _is_crossing(tags)
            or _road_vertical_kind(tags) in ("tunnel", "conflict")
        ):
            continue
        try:
            geometry = shape(feature.geometry)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        lines = (
            [geometry] if isinstance(geometry, LineString)
            else list(geometry.geoms) if isinstance(geometry, MultiLineString)
            else []
        )
        for line in lines:
            coordinates = list(line.coords)
            closed = len(coordinates) > 2 and coordinates[0] == coordinates[-1]
            for index, coordinate in enumerate(coordinates):
                if closed and index == len(coordinates) - 1:
                    continue
                key = tuple(round(float(value), 10) for value in coordinate[:2])
                end = not closed and index in (0, len(coordinates) - 1)
                degrees[key] = degrees.get(key, 0) + (1 if end else 2)
    return degrees


def _road_network_node_arms(
    scene: Scene,
    defaults: MeshSettings | None = None,
) -> dict[tuple[float, float], list[tuple[float, float, float]]]:
    """List the road arms leaving every mapped vertex.

    Each arm is (width_m, ux, uy): the way's width and the unit direction,
    in local east/north metres, from the vertex along the way. A way passing
    through a vertex gives two arms, a way ending there one. The same ways
    count as in ``_road_network_node_degrees``.
    """
    from shapely.geometry import LineString, MultiLineString, shape

    arms: dict[tuple[float, float], list[tuple[float, float, float]]] = {}
    for feature in scene.features:
        tags = feature.tags
        if (
            feature.rule.family != "road"
            or not tags.get("highway")
            or _is_crossing(tags)
            or _road_vertical_kind(tags) in ("tunnel", "conflict")
        ):
            continue
        try:
            geometry = shape(feature.geometry)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        lines = (
            [geometry] if isinstance(geometry, LineString)
            else list(geometry.geoms) if isinstance(geometry, MultiLineString)
            else []
        )
        width = _road_width_m(tags, defaults)
        for line in lines:
            coordinates = [tuple(c[:2]) for c in line.coords]
            if len(coordinates) < 2:
                continue
            closed = len(coordinates) > 2 and coordinates[0] == coordinates[-1]
            count = len(coordinates)
            for index, coordinate in enumerate(coordinates):
                if closed and index == count - 1:
                    continue
                key = tuple(round(float(value), 10) for value in coordinate)
                neighbours = []
                if index > 0:
                    neighbours.append(coordinates[index - 1])
                elif closed:
                    neighbours.append(coordinates[-2])
                if index < count - 1:
                    neighbours.append(coordinates[index + 1])
                metres_per_lon = 111_320.0 * math.cos(math.radians(coordinate[1]))
                for other in neighbours:
                    dx = (other[0] - coordinate[0]) * metres_per_lon
                    dy = (other[1] - coordinate[1]) * 111_320.0
                    length = math.hypot(dx, dy)
                    if length > 1e-9:
                        arms.setdefault(key, []).append(
                            (width, dx / length, dy / length)
                        )
    return arms


# A branch continues a wider way at a junction (a carriageway splitting or
# merging) when it leaves within this angle of that way's straight-on line.
_CONTINUATION_ANGLE_DEG = 35.0


def _taper_ribbon(line, half_start, half_end):
    """A ribbon along ``line`` whose half width runs linearly between ends.

    A half width is a number or a (left, right) pair, left being the side to
    the left of the line's direction. Flat across at both ends; discs at
    interior samples fill the bends on the narrower side.
    """
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    def sides(value):
        return (value, value) if isinstance(value, (int, float)) else value

    left_start, right_start = sides(half_start)
    left_end, right_end = sides(half_end)
    length = line.length
    count = max(2, int(math.ceil(length / 1.0)) + 1)
    pieces, discs = [], []
    previous = None
    for i in range(count):
        s = length * i / (count - 1)
        f = s / length if length else 1.0
        left = left_start + (left_end - left_start) * f
        right = right_start + (right_end - right_start) * f
        a = line.interpolate(max(0.0, s - 0.05))
        b = line.interpolate(min(length, s + 0.05))
        dx, dy = b.x - a.x, b.y - a.y
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        p = line.interpolate(s)
        edge = ((p.x + nx * left, p.y + ny * left),
                (p.x - nx * right, p.y - ny * right))
        if previous is not None:
            quad = Polygon([previous[0], edge[0], edge[1], previous[1]])
            if not quad.is_valid:
                quad = quad.buffer(0)
            pieces.append(quad)
        if 0 < i < count - 1:
            discs.append(Point(p.x, p.y).buffer(min(left, right), quad_segs=8))
        previous = edge
    if discs:
        # Discs fill the bends but must not poke past the flat ends.
        reach = max(left_start, right_start, left_end, right_end)
        pieces.append(unary_union(discs).intersection(
            line.buffer(reach + 0.01, cap_style=2, join_style=1)
        ))
    return unary_union(pieces)


# A mapped bridge outline is narrowed over at most this length where a way
# leaves it, so a long taper never eats a whole deck.
_OUTLINE_TAPER_MAX_M = 60.0


def _taper_outline_exits(
    outline, carried, defaults: MeshSettings | None = None, continues=None,
):
    """Narrow a mapped bridge outline to the roads where they leave it.

    ``carried`` holds (line, width_m) for the ways on the deck, in lon/lat.
    Where a way crosses the outline's edge, the outline within a corridor
    along the way is replaced by a ribbon tapering from the road's width at
    the edge to the outline's own width inside, at
    ``road_width_taper_m_per_m``. Ways side by side share the gap between
    them at the midpoint. A way ending on the edge is tapered only when
    ``continues(point)`` says another way goes on from there. Returns
    (outline, exits_tapered).
    """
    from shapely.affinity import scale
    from shapely.geometry import LineString, MultiPoint, Point
    from shapely.ops import substring, unary_union

    if outline.is_empty or not carried:
        return outline, 0
    continues = continues or (lambda _point: False)
    centre_lat = outline.centroid.y
    mx = 111_320.0 * math.cos(math.radians(centre_lat))
    my = 111_320.0

    def to_m(g):
        return scale(g, xfact=mx, yfact=my, origin=(0, 0))

    def to_ll(g):
        return scale(g, xfact=1.0 / mx, yfact=1.0 / my, origin=(0, 0))

    taper_m_per_m = float((defaults or NEUTRAL_SETTINGS).road_width_taper_m_per_m)
    minimum = float((defaults or NEUTRAL_SETTINGS).road_width_transition_length_m)
    shape_m = to_m(outline)
    if not shape_m.is_valid:
        shape_m = shape_m.buffer(0)
    lines = [(to_m(line), width / 2.0) for line, width in carried]
    removed, kept = [], []
    tapered = 0
    for index, (line, half) in enumerate(lines):
        if line.geom_type != "LineString" or line.length <= 0:
            continue
        crossings = line.intersection(shape_m.boundary)
        points = (
            [crossings] if crossings.geom_type == "Point"
            else list(crossings.geoms) if isinstance(crossings, MultiPoint)
            or crossings.geom_type == "GeometryCollection"
            else []
        )
        for point in points:
            if point.geom_type != "Point":
                continue
            s = line.project(point)
            if min(s, line.length - s) < 0.5 and not continues(
                to_ll(point)
            ):
                # The way ends on the edge and nothing goes on from there.
                continue
            inward = None
            for sign in (1.0, -1.0):
                probe = s + sign * 1.0
                if 0.0 <= probe <= line.length and shape_m.contains(
                    line.interpolate(probe)
                ):
                    inward = sign
                    break
            if inward is None:
                continue
            # The way's run inside the outline from this edge.
            far = line.length if inward > 0 else 0.0
            inside = substring(line, s, far)
            run = inside.intersection(shape_m)
            if run.geom_type != "LineString":
                parts = [g for g in getattr(run, "geoms", []) if g.length > 0]
                run = min(parts, key=lambda g: g.distance(point), default=None)
                if run is None:
                    continue
            if run.distance(point) >= 0.5:
                continue
            ends = [Point(run.coords[0]), Point(run.coords[-1])]
            far_end = max(ends, key=lambda e: e.distance(point))
            available = inside.project(far_end)
            if shape_m.boundary.distance(far_end) < 0.05:
                # The way leaves again on the far side: share the run.
                available /= 2.0
            if available <= 1.0:
                continue
            def section(at):
                """The outline's (left, right) extent across the way at ``at``,
                each side stopping half way to the next carried way."""
                a = inside.interpolate(max(0.0, at - 0.05))
                b = inside.interpolate(min(inside.length, at + 0.05))
                c = inside.interpolate(at)
                dx, dy = b.x - a.x, b.y - a.y
                norm = math.hypot(dx, dy) or 1.0
                nx, ny = -dy / norm, dx / norm
                chord = LineString([
                    (c.x - nx * 200.0, c.y - ny * 200.0),
                    (c.x + nx * 200.0, c.y + ny * 200.0),
                ]).intersection(shape_m)
                pieces = (
                    [chord] if chord.geom_type == "LineString"
                    else [g for g in getattr(chord, "geoms", [])
                          if g.geom_type == "LineString"]
                )
                piece = min(pieces, key=lambda g: g.distance(c), default=None)
                if piece is None:
                    return half, half
                offsets = [
                    (x - c.x) * nx + (y - c.y) * ny for x, y in piece.coords
                ]
                left, right = max(max(offsets), 0.0), max(-min(offsets), 0.0)
                for other_index, (other, _half) in enumerate(lines):
                    if other_index == index:
                        continue
                    hit = other.intersection(piece)
                    for g in (
                        [hit] if hit.geom_type == "Point"
                        else list(getattr(hit, "geoms", []))
                    ):
                        if g.geom_type != "Point":
                            continue
                        t = (g.x - c.x) * nx + (g.y - c.y) * ny
                        if t > 1e-6:
                            left = min(left, t / 2.0)
                        elif t < -1e-6:
                            right = min(right, -t / 2.0)
                return max(left, half), max(right, half)

            def taper_length(left, right):
                change = (left - half) + (right - half)
                return change, min(
                    available, _OUTLINE_TAPER_MAX_M,
                    max(minimum, taper_m_per_m * change),
                )

            # Measure just inside the edge for the taper's length, then again
            # where the taper ends, so the ribbon meets the outline there.
            left, right = section(min(2.0, available / 2.0))
            change, length = taper_length(left, right)
            if change <= 0.25:
                continue
            left, right = section(length)
            change, length = taper_length(left, right)
            if change <= 0.25:
                continue
            stretch = substring(inside, 0.0, length)
            margin = 1.0 + 0.5 * max(left, right)
            # Start the corridor a little outside the edge, so no sliver is
            # left between a slanted edge and its square start.
            first, second = stretch.coords[0], stretch.coords[1]
            run_dx, run_dy = second[0] - first[0], second[1] - first[1]
            run_norm = math.hypot(run_dx, run_dy) or 1.0
            back = max(left, right) + margin
            corridor = LineString([(
                first[0] - run_dx / run_norm * back,
                first[1] - run_dy / run_norm * back,
            )] + list(stretch.coords))
            removed.append(_taper_ribbon(
                corridor, (left + margin, right + margin),
                (left + margin, right + margin),
            ))
            tapered += 1
            kept.append(_taper_ribbon(stretch, half, (left, right)))
    if not removed:
        return outline, 0
    trimmed = shape_m.difference(unary_union(removed)).union(unary_union(kept))
    if not trimmed.is_valid:
        trimmed = trimmed.buffer(0)
    return to_ll(trimmed), tapered


def _transport_end_degrees(features) -> dict[tuple[float, float], int]:
    """Road and railway way ends at each vertex (a way passing counts 2)."""
    from shapely.geometry import LineString, shape

    degrees: dict[tuple[float, float], int] = {}
    for feature in features:
        if feature.rule.family not in ("road", "railway"):
            continue
        try:
            line = shape(feature.geometry)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        if not isinstance(line, LineString):
            continue
        coordinates = list(line.coords)
        for index, coordinate in enumerate(coordinates):
            key = tuple(round(float(value), 10) for value in coordinate[:2])
            end = index in (0, len(coordinates) - 1)
            degrees[key] = degrees.get(key, 0) + (1 if end else 2)
    return degrees


def _road_surface_geometry(
    geom, tags: dict, defaults: MeshSettings | None = None, *, cap_style: int = 1,
    flat_endpoint_coordinates: set[tuple[float, float]] | None = None,
    node_widths_m: dict[tuple[float, float], float] | None = None,
    node_degrees: dict[tuple[float, float], int] | None = None,
    node_arms: dict[tuple[float, float], list] | None = None,
):
    """Buffer road centre lines by their real-world width in local metres.

    Ends are round at a dead end or where the road goes on into another
    way, and square at a junction of three or more ways, where the corner
    fillets of ``_junction_fillets`` close the shape. An end meeting a wider
    way it continues (the next way, or at a junction a carriageway it splits
    from or merges into) tapers from that width over
    ``road_width_taper_m_per_m`` metres per metre of width change.
    """
    if (
        geom.geom_type in ("Polygon", "MultiPolygon")
        and tags.get("highway")
        and tags.get("area") != "yes"
    ):
        geom = geom.boundary
    if geom.geom_type not in ("LineString", "MultiLineString"):
        return geom
    from shapely.affinity import scale

    centre_lat = geom.centroid.y
    metres_per_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    metres_per_lat = 111_320.0
    if metres_per_lon <= 0:
        return geom
    metric = scale(
        geom, xfact=metres_per_lon, yfact=metres_per_lat, origin=(0, 0)
    )
    half_width = _road_width_m(tags, defaults) / 2.0
    if flat_endpoint_coordinates or node_widths_m or node_degrees or node_arms:
        from shapely.geometry import Point
        from shapely.ops import substring, unary_union

        buffered_parts = [metric.buffer(
            half_width, cap_style=2, join_style=1
        )]
        taper_m_per_m = float((defaults or NEUTRAL_SETTINGS).road_width_taper_m_per_m)
        minimum_transition = float((defaults or NEUTRAL_SETTINGS).road_width_transition_length_m)
        continuation_cos = math.cos(math.radians(_CONTINUATION_ANGLE_DEG))

        def at_junction(key):
            return (node_degrees or {}).get(key, 0) >= 3

        def target_width(key, ux, uy):
            own = half_width * 2.0
            if node_arms is not None and key in node_arms:
                arms = node_arms[key]
                if at_junction(key):
                    # Only a wider way this branch carries straight on from:
                    # a carriageway splitting or merging, not a side road.
                    arms = [
                        arm for arm in arms
                        if -(ux * arm[1] + uy * arm[2]) >= continuation_cos
                    ]
                return max([own] + [arm[0] for arm in arms])
            if at_junction(key):
                return own
            return max(own, (node_widths_m or {}).get(key, own))

        lines = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        metric_lines = (
            list(metric.geoms) if metric.geom_type == "MultiLineString" else [metric]
        )
        for geographic_line, metric_line in zip(lines, metric_lines):
            geographic_coordinates = list(geographic_line.coords)
            metric_coordinates = list(metric_line.coords)
            length = metric_line.length
            if len(metric_coordinates) < 2 or length <= 1e-9:
                continue
            for at_start in (True, False):
                geographic = (
                    geographic_coordinates[0] if at_start
                    else geographic_coordinates[-1]
                )
                key = tuple(round(float(value), 10) for value in geographic[:2])
                ordered = (
                    metric_coordinates if at_start
                    else metric_coordinates[::-1]
                )
                endpoint = ordered[0]
                neighbour = next(
                    (c for c in ordered[1:] if math.hypot(
                        c[0] - endpoint[0], c[1] - endpoint[1]
                    ) > 1e-9),
                    None,
                )
                if neighbour is None:
                    continue
                dx = neighbour[0] - endpoint[0]
                dy = neighbour[1] - endpoint[1]
                norm = math.hypot(dx, dy)
                target_half = target_width(key, dx / norm, dy / norm) / 2.0
                if target_half > half_width + 1e-9:
                    # Taper from the wider way's width back to this one's.
                    transition = min(length, max(
                        minimum_transition,
                        taper_m_per_m * 2.0 * (target_half - half_width),
                    ))
                    piece = (
                        substring(metric_line, 0.0, transition) if at_start
                        else substring(metric_line, length, length - transition)
                    )
                    buffered_parts.append(
                        _taper_ribbon(piece, target_half, half_width)
                    )
                elif (
                    key not in (flat_endpoint_coordinates or set())
                    and not at_junction(key)
                ):
                    buffered_parts.append(Point(endpoint).buffer(half_width))
        buffered = unary_union(buffered_parts)
    else:
        buffered = metric.buffer(
            half_width, cap_style=cap_style, join_style=1
        )
    return scale(
        buffered, xfact=1.0 / metres_per_lon, yfact=1.0 / metres_per_lat,
        origin=(0, 0),
    )


def _junction_fillets(
    geometry,
    junctions: list[tuple[float, float, float]],
    radius_m: float,
    origin,
    keep_out=None,
):
    """Round the inner corners of a surface where roads meet.

    A morphological closing (grow by the radius, shrink back) fills every
    re-entrant corner with an arc of the radius. It is kept only within each
    junction's reach (its widest half width plus the radius) so separate
    roads elsewhere never merge, and never enters ``keep_out``.
    ``junctions`` holds (lon, lat, reach_m).
    """
    if (
        geometry is None or geometry.is_empty or radius_m <= 0 or not junctions
    ):
        return geometry
    from shapely.geometry import Point
    from shapely.ops import unary_union

    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    metric = _geometry_to_metric(geometry, origin)
    discs = unary_union([
        Point(*lonlat_to_m(lon, lat, origin)).buffer(reach)
        for lon, lat, reach in junctions
    ])
    local = metric.intersection(discs.buffer(2.0 * radius_m))
    if local.is_empty:
        return geometry
    closed = local.buffer(radius_m, join_style=1).buffer(
        -radius_m, join_style=1
    )
    fill = closed.difference(metric).intersection(discs)
    if keep_out is not None and not keep_out.is_empty:
        fill = fill.difference(_geometry_to_metric(keep_out, origin))
    if fill.is_empty:
        return geometry
    fill = _geometry_to_lonlat(fill, origin)
    try:
        return unary_union([geometry, fill])
    except Exception as exc:
        record("transport", exc, outcome=FALLBACK)
        # Unions of many buffered ways can come out slightly invalid.
        return unary_union([geometry.buffer(0), fill.buffer(0)])


def _inferred_sidewalk_geometry(
    geom, tags: dict, defaults: MeshSettings | None = None, *, infer_all: bool = False,
):
    """Create profile-requested sidewalk bands surrounding a carriageway.

    The road footprint is subtracted later, so both surfaces share an exact
    boundary and never become overlapping parallel road solids. One-sided OSM
    tags follow the way direction through bends; this is intentionally local
    to each way, so junction joining remains a separate topology step.
    """
    left, right = _sidewalk_tag_sides(tags, infer_all=infer_all)
    if not (left or right):
        return None
    from shapely.affinity import scale

    if geom.geom_type not in ("LineString", "MultiLineString"):
        return None
    centre_lat = geom.centroid.y
    metres_per_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    if metres_per_lon <= 0:
        return None
    metric = scale(geom, xfact=metres_per_lon, yfact=111_320.0, origin=(0, 0))
    defaults = defaults or NEUTRAL_SETTINGS
    road_half = _road_width_m(tags, defaults) / 2.0
    width = float(defaults.default_sidewalk_width_m)
    outer = metric.buffer(road_half + width)
    inner = metric.buffer(road_half)
    band = outer.difference(inner)
    if left != right:
        # GEOS offsets every segment and joins it according to the local path
        # direction. It may return a multi-line around sharp turns, which is
        # still safe to buffer into the requested continuous band.
        if metric.geom_type != "LineString":
            return None
        try:
            side = metric.parallel_offset(
                road_half + width / 2.0, "left" if left else "right"
            )
            if side.is_empty:
                return None
            band = side.buffer(width / 2.0)
        except Exception as exc:
            record("transport", exc)
            return None
    # Offset curves can have tiny self-intersections at very tight bends.
    # Repair those before converting back to geographic coordinates.
    band = band.buffer(0)
    if band.is_empty:
        return None
    return scale(band, xfact=1.0 / metres_per_lon, yfact=1.0 / 111_320.0, origin=(0, 0))


def _railway_surface_geometry(
    geom, tags: dict, defaults: MeshSettings | None = None, *, cap_style: int = 1,
    flat_endpoint_coordinates: set[tuple[float, float]] | None = None,
):
    """Buffer a surface railway centre line into a printable track bed."""
    if geom.geom_type not in ("LineString", "MultiLineString"):
        return geom
    from shapely.affinity import scale

    centre_lat = geom.centroid.y
    metres_per_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    metres_per_lat = 111_320.0
    if metres_per_lon <= 0:
        return geom
    metric = scale(
        geom, xfact=metres_per_lon, yfact=metres_per_lat, origin=(0, 0)
    )
    half_width = _railway_width_m(tags, defaults) / 2.0
    if flat_endpoint_coordinates:
        from shapely.geometry import Point
        from shapely.ops import unary_union

        buffered_parts = [metric.buffer(
            half_width, cap_style=2, join_style=2
        )]
        lines = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        metric_lines = (
            list(metric.geoms) if metric.geom_type == "MultiLineString" else [metric]
        )
        for geographic_line, metric_line in zip(lines, metric_lines):
            for geographic, local in zip(
                (geographic_line.coords[0], geographic_line.coords[-1]),
                (metric_line.coords[0], metric_line.coords[-1]),
            ):
                key = tuple(round(float(value), 10) for value in geographic[:2])
                if key not in flat_endpoint_coordinates:
                    buffered_parts.append(Point(local).buffer(half_width))
        buffered = unary_union(buffered_parts)
    else:
        buffered = metric.buffer(
            half_width, cap_style=cap_style, join_style=2
        )
    return scale(
        buffered,
        xfact=1.0 / metres_per_lon,
        yfact=1.0 / metres_per_lat,
        origin=(0, 0),
    )


def _rail_platform_footprint_geometry(geom, tags: dict, defaults: MeshSettings | None = None):
    """Return the physical footprint of an area- or centreline-mapped platform."""
    if geom.geom_type not in ("LineString", "MultiLineString"):
        return geom
    from shapely.affinity import scale

    defaults = defaults or NEUTRAL_SETTINGS
    width = parse_osm_length(tags.get("width"))
    if width is None or not 0.5 <= width <= 100.0:
        width = float(defaults.rail_platform_default_width_m)
    metres_per_lon = max(
        1.0, 111_320.0 * math.cos(math.radians(geom.centroid.y))
    )
    metric = scale(geom, xfact=metres_per_lon, yfact=111_320.0, origin=(0, 0))
    buffered = metric.buffer(width / 2.0, cap_style=2, join_style=2)
    return scale(buffered, xfact=1.0 / metres_per_lon,
                 yfact=1.0 / 111_320.0, origin=(0, 0))


def build_rail_platform_mesh(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    scale: float = 1.0,
    render_defaults: MeshSettings | None = None,
) -> trimesh.Trimesh | None:
    """Build a raised, terrain-following slab for a mapped rail platform."""
    tags = _feature_tags(feature)
    if not (tags.get("railway") == "platform"
            or tags.get("public_transport") == "platform"):
        return None
    try:
        from shapely.geometry import box, shape

        footprint = _rail_platform_footprint_geometry(
            shape(_feature_geometry(feature)), tags, render_defaults
        ).intersection(box(bbox.west, bbox.south, bbox.east, bbox.north))
    except Exception as exc:
        record("transport", exc, feature)
        return None
    if footprint.is_empty or footprint.geom_type not in ("Polygon", "MultiPolygon"):
        return None
    height = parse_osm_length(tags.get("height"))
    if height is None or not 0.05 <= height <= 5.0:
        height = float((render_defaults or NEUTRAL_SETTINGS).rail_platform_height_m)
    mesh = _build_terrain_profiled_prism(
        footprint, bbox, dem_points, min_elev, height,
        PART_COLORS["railway"], scale,
    )
    if mesh is not None:
        mesh.metadata["semantic_class"] = "rail_platform"
    return mesh


def _rail_indication_footprints(geometry, tags: dict, defaults: MeshSettings):
    """Return paired geographic rail-rib footprints for line geometry."""
    try:
        from shapely.affinity import scale as geometry_scale

        if geometry.geom_type not in ("LineString", "MultiLineString"):
            return []
        metres_per_lon = max(
            1.0, 111_320.0 * math.cos(math.radians(geometry.centroid.y))
        )
        metric = geometry_scale(
            geometry, xfact=metres_per_lon, yfact=111_320.0, origin=(0, 0)
        )
        gauge = parse_osm_gauge(tags.get("gauge")) or 1.435
        rail_width = float(defaults.railway_rail_width_m)
        relief = float(defaults.railway_rail_relief_m)
        footprints = []
        lines = list(metric.geoms) if metric.geom_type == "MultiLineString" else [metric]
        for line in lines:
            for side in ("left", "right"):
                rail = line.parallel_offset(gauge / 2.0, side, join_style=2)
                if not rail.is_empty:
                    footprints.append(rail.buffer(
                        rail_width / 2.0, cap_style=2, join_style=2
                    ))
        return [
            geometry_scale(
                footprint, xfact=1.0 / metres_per_lon,
                yfact=1.0 / 111_320.0, origin=(0, 0),
            )
            for footprint in footprints
        ]
    except Exception as exc:
        record("transport", exc)
        return []


def build_surface_rail_indication_meshes(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    scale: float = 1.0,
    render_defaults: MeshSettings | None = None,
    profile=None,
) -> list[trimesh.Trimesh]:
    """Build paired tactile rail ribs for an ordinary surface railway."""
    tags = _feature_tags(feature)
    defaults = render_defaults or NEUTRAL_SETTINGS
    if (
        not defaults.railway_rail_indications
        or tags.get("railway") == "tram"
        or _railway_omission_reason(tags) is not None
    ):
        return []
    try:
        from shapely.geometry import box, shape

        patch = box(bbox.west, bbox.south, bbox.east, bbox.north)
        footprints = [
            footprint.intersection(patch)
            for footprint in _rail_indication_footprints(
                shape(_feature_geometry(feature)), tags, defaults
            )
        ]
    except Exception as exc:
        record("transport", exc, feature)
        return []

    relief = float(defaults.railway_rail_relief_m)
    meshes = []
    for footprint in footprints:
        if footprint.is_empty:
            continue
        mesh = _build_terrain_profiled_prism(
            footprint, bbox, dem_points, min_elev, relief,
            PART_COLORS["railway"], scale,
            top_offset=(
                (lambda lon, lat: profile.raise_at("railway", lon, lat))
                if profile is not None and profile.raises("railway")
                else None
            ),
        )
        if mesh is not None and not mesh.is_empty:
            mesh.metadata["semantic_class"] = "rail_indication"
            meshes.append(mesh)
    return meshes


def _line_endpoints_for_mesh(feature: SceneFeature) -> set[tuple[float, float]]:
    geometry = feature.geometry
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "LineString" and len(coordinates) >= 2:
        return {tuple(coordinates[0][:2]), tuple(coordinates[-1][:2])}
    if geometry.get("type") == "MultiLineString":
        return {
            tuple(line[index][:2])
            for line in coordinates if len(line) >= 2
            for index in (0, -1)
        }
    return set()
