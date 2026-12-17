"""Monotone river profiles.

The 30 m DEM puts bridges, banks and noise into river beds, so water drawn on
it climbs uphill. Here the mapped waterways form a network (way direction =
flow), every channel gets one height profile that never rises downstream, and
the DEM is conditioned to it: grid samples in the channel take the profile,
samples are added along the channel (centre and both edges) so narrow streams
between grid samples follow it too, and banks are eased to it.

The profile is the least-squares non-increasing fit (pool-adjacent-violators)
to the bed: the lowest DEM across the channel and within 15 m along it (a
bridge deck or a bank in the DEM is not the bed). Strokes are fitted one at a time, the
main rivers first: a stroke runs downstream through junctions while it stays
the main branch (best class, same name, longest upstream). Heights already
fixed where a stroke meets an earlier one, and the sea and lake levels, are
anchors it may not cross, so a tributary never ends below the river it joins.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Lower ranks are fitted first and win at junctions.
_RANK = {"river": 0, "tidal_channel": 0, "canal": 1, "stream": 2, "drain": 3, "ditch": 3}
_KEY_M = 0.01  # node identity, metres
_BED_WINDOW_M = 15.0  # along the channel, each way


@dataclass
class _Edge:
    start: tuple
    end: tuple
    rank: int
    name: str
    width_m: float


@dataclass
class _Stroke:
    edges: list = field(default_factory=list)

    @property
    def rank(self) -> int:
        return min(edge.rank for edge in self.edges)

    @property
    def length(self) -> float:
        return sum(math.dist(edge.start, edge.end) for edge in self.edges)


def fit_non_increasing(values) -> np.ndarray:
    """Least-squares non-increasing sequence (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [sum, count]
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    return np.concatenate([np.full(count, total / count) for total, count in blocks]) if blocks else np.zeros(0)


def _fit_with_anchors(targets: np.ndarray, anchors: dict[int, float]) -> tuple[np.ndarray, int]:
    """Fit between fixed samples: each run is fitted, then held between the
    anchor upstream (upper bound) and downstream (lower bound) of it.
    Returns the profile and the number of anchor pairs that disagree."""
    result = np.asarray(targets, dtype=float).copy()
    conflicts = 0
    order = sorted(anchors)
    bounds = [-1, *order, len(targets)]
    for left, right in zip(bounds, bounds[1:]):
        run = slice(left + 1, right)
        if right - left <= 1:
            continue
        upper = anchors.get(left, math.inf)
        lower = anchors.get(right, -math.inf)
        if lower > upper:
            conflicts += 1
            lower = upper
        result[run] = np.clip(fit_non_increasing(targets[run]), lower, upper)
    for index, value in anchors.items():
        result[index] = value
    return result, conflicts


def _key(point) -> tuple:
    return (round(point[0] / _KEY_M), round(point[1] / _KEY_M))


def _strokes(edges: list[_Edge]) -> list[_Stroke]:
    """Join edges into strokes that follow the main branch through junctions."""
    incoming: dict[tuple, list[_Edge]] = {}
    outgoing: dict[tuple, list[_Edge]] = {}
    for edge in edges:
        outgoing.setdefault(edge.start, []).append(edge)
        incoming.setdefault(edge.end, []).append(edge)

    upstream: dict[int, float] = {}

    def upstream_length(edge: _Edge) -> float:
        """Length of the longest path ending with ``edge`` (cycles cut)."""
        stack, seen = [(edge, False)], set()
        while stack:
            current, done = stack.pop()
            if id(current) in upstream:
                continue
            feeders = [e for e in incoming.get(current.start, []) if id(e) not in seen]
            if done or not feeders:
                upstream[id(current)] = math.dist(current.start, current.end) + max(
                    (upstream.get(id(e), 0.0) for e in incoming.get(current.start, [])), default=0.0)
                continue
            seen.add(id(current))
            stack.append((current, True))
            stack.extend((e, False) for e in feeders if id(e) not in upstream)
        return upstream[id(edge)]

    def best(candidates: list[_Edge], name: str) -> _Edge | None:
        if not candidates:
            return None
        return min(candidates, key=lambda e: (e.rank, e.name != name, -upstream_length(e)))

    main_out = {node: best(out, "") for node, out in outgoing.items()}
    main_in = {node: best(inc, main_out[node].name if main_out.get(node) else "")
               for node, inc in incoming.items()}
    following: dict[int, _Edge] = {}
    continued: set[int] = set()
    for node, edge_in in main_in.items():
        edge_out = main_out.get(node)
        if edge_in is not None and edge_out is not None and id(edge_out) not in continued:
            following[id(edge_in)] = edge_out
            continued.add(id(edge_out))
    strokes, used = [], set()
    for edge in edges:
        if id(edge) in continued or id(edge) in used:
            continue
        stroke, current = _Stroke(), edge
        while current is not None and id(current) not in used:
            stroke.edges.append(current)
            used.add(id(current))
            current = following.get(id(current))
        strokes.append(stroke)
    # Loops with no entry (a braided ring): start anywhere.
    for edge in edges:
        if id(edge) not in used:
            stroke, current = _Stroke(), edge
            while current is not None and id(current) not in used:
                stroke.edges.append(current)
                used.add(id(current))
                current = following.get(id(current))
            strokes.append(stroke)
    return sorted(strokes, key=lambda s: (s.rank, -s.length))


def _samples(stroke: _Stroke, step_m: float, bounds):
    """Points along a stroke: ``(xy, width, node key or None, unit normal)``,
    for the parts of it within ``bounds`` (west, south, east, north, metres).
    The stroke keeps its order across stretches outside: a river that leaves
    the patch and comes back is still one profile."""
    west, south, east, north = bounds
    out = []
    for edge in stroke.edges:
        a, b = np.asarray(edge.start), np.asarray(edge.end)
        length = float(np.hypot(*(b - a)))
        if (length <= 1e-9 or max(a[0], b[0]) < west or min(a[0], b[0]) > east
                or max(a[1], b[1]) < south or min(a[1], b[1]) > north):
            continue
        normal = np.array([-(b - a)[1], (b - a)[0]]) / length
        count = max(1, math.ceil(length / step_m))
        for k in range(count):
            out.append((a + (b - a) * k / count, edge.width_m, edge.start if k == 0 else None, normal))
    last = stroke.edges[-1]
    a, b = np.asarray(last.start), np.asarray(last.end)
    length = max(float(np.hypot(*(b - a))), 1e-9)
    out.append((b, last.width_m, last.end, np.array([-(b - a)[1], (b - a)[0]]) / length))
    return [sample for sample in out
            if west <= sample[0][0] <= east and south <= sample[0][1] <= north]


def condition_dem_to_rivers(bbox, dem_points, scene, defaults, *, sea=None, sea_level_m=None,
                            lakes=()) -> tuple[list[dict], dict]:
    """Condition the DEM to monotone river profiles. ``sea`` and lake
    polygons are lon/lat; lakes are ``(polygon, level)`` pairs."""
    import shapely
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.ndimage import minimum_filter1d
    from scipy.spatial import cKDTree
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    from .geo import feature_step_m, lonlat_to_m
    from .features import _is_flowing_water, _is_surface_water, _waterway_width_m
    from .geo import _geometry_to_lonlat, _geometry_to_metric, _origin
    from .water import _smoothstep

    report = {
        "strokes": 0, "samples": 0, "anchored_samples": 0, "uphill_before_m": 0.0,
        "max_lowering_m": 0.0, "max_raise_m": 0.0, "anchor_conflicts": 0,
        "channel_samples_set": 0, "bank_samples_eased": 0, "added_points": 0,
        "areas_levelled": 0, "areas_without_centreline": 0,
    }
    if defaults.river_profile != "monotone" or not dem_points:
        return dem_points, report
    origin = _origin(bbox)
    patch_m = _geometry_to_metric(box(bbox.west, bbox.south, bbox.east, bbox.north), origin)
    inner = patch_m.buffer(-0.5)
    lines, areas = [], []
    for feature in scene.features:
        tags = feature.tags
        if not (feature.is_renderable and feature.rule.family == "water"
                and _is_surface_water(tags) and _is_flowing_water(tags)):
            continue
        geometry = shape(feature.geometry)
        if geometry.geom_type in ("LineString", "MultiLineString"):
            lines.append((_geometry_to_metric(geometry, origin), tags))
        elif geometry.geom_type in ("Polygon", "MultiPolygon"):
            areas.append(_geometry_to_metric(geometry, origin).intersection(patch_m))
    if not lines:
        report["areas_without_centreline"] = len(areas)
        return dem_points, report

    edges = []
    for geometry, tags in lines:
        # Whole ways: their order holds across stretches outside the patch.
        parts = getattr(geometry, "geoms", [geometry])
        width = _waterway_width_m(tags, defaults)
        rank = _RANK.get(str(tags.get("waterway", "")), 1 if tags.get("water") == "canal" else 0)
        for part in parts:
            if part.geom_type != "LineString" or part.is_empty:
                continue
            coords = [tuple(c[:2]) for c in part.coords]
            for a, b in zip(coords, coords[1:]):
                ka, kb = _key(a), _key(b)
                if ka != kb:
                    edges.append(_Edge((ka[0] * _KEY_M, ka[1] * _KEY_M), (kb[0] * _KEY_M, kb[1] * _KEY_M),
                                       rank, str(tags.get("name", "")), width))
    if not edges:
        return dem_points, report

    grid_xy = np.asarray([lonlat_to_m(p["lon"], p["lat"], origin) for p in dem_points])
    elevations = np.asarray([float(p["elev"]) for p in dem_points])
    surface = LinearNDInterpolator(grid_xy, elevations)
    nearest = NearestNDInterpolator(grid_xy, elevations)

    def dem(points):
        points = np.atleast_2d(points)
        values = surface(points)
        missing = np.isnan(values)
        if missing.any():
            values[missing] = nearest(points[missing])
        return values

    sea_m = _geometry_to_metric(sea, origin) if sea is not None and not sea.is_empty else None
    lakes_m = [(_geometry_to_metric(polygon, origin), float(level)) for polygon, level in lakes]

    def fixed_level(points):
        """Sea or lake level at each point, NaN elsewhere."""
        levels = np.full(len(points), np.nan)
        locations = shapely.points(points)
        if sea_m is not None and sea_level_m is not None:
            levels[shapely.covers(sea_m, locations)] = sea_level_m
        for polygon, level in lakes_m:
            inside = shapely.covers(polygon, locations) & np.isnan(levels)
            levels[inside] = level
        return levels

    step_m = feature_step_m(bbox, max(2.0, min(10.0, float(bbox.dem_res_m) / 2.0)))
    node_level: dict[tuple, float] = {}
    sample_xy, sample_z, sample_width, sample_normal = [], [], [], []
    strokes = _strokes(edges)
    for stroke in strokes:
        samples = _samples(stroke, step_m, patch_m.bounds)
        if len(samples) < 2:
            continue
        xy = np.asarray([s[0] for s in samples])
        widths = np.asarray([s[1] for s in samples])
        normals = np.asarray([s[3] for s in samples])
        # The lowest DEM across the channel: banks lift the centre sample.
        across = [dem(xy + normals * (f * widths / 2.0)[:, None]) for f in (-0.9, 0.0, 0.9)]
        # Bridges and banks put the DEM above the water for a deck's width:
        # the bed is the lowest ground within ``_BED_WINDOW_M`` along it.
        lowest = np.minimum.reduce(across)
        targets = minimum_filter1d(lowest, size=2 * math.ceil(_BED_WINDOW_M / step_m) + 1, mode="nearest")
        anchors: dict[int, float] = {}
        levels = fixed_level(xy)
        for index, level in enumerate(levels):
            if not np.isnan(level):
                anchors[index] = float(level)
        for index, sample in enumerate(samples):
            node = sample[2]
            if node is not None and node in node_level and index not in anchors:
                anchors[index] = node_level[node]
        profile, conflicts = _fit_with_anchors(targets, anchors)
        report["anchor_conflicts"] += conflicts
        report["anchored_samples"] += len(anchors)
        report["uphill_before_m"] += float(np.clip(np.diff(lowest), 0.0, None).sum())
        for sample, value in zip(samples, profile):
            if sample[2] is not None:
                node_level.setdefault(sample[2], float(value))
        free = np.isnan(levels)
        sample_xy.append(xy[free])
        sample_z.append(profile[free])
        sample_width.append(widths[free])
        sample_normal.append(normals[free])
        report["strokes"] += 1
        report["samples"] += int(free.sum())
    if not sample_xy:
        return dem_points, report
    sample_xy = np.concatenate(sample_xy)
    sample_z = np.concatenate(sample_z)
    sample_width = np.concatenate(sample_width)
    sample_normal = np.concatenate(sample_normal)
    if not len(sample_xy):
        # Every sample was held at a fixed level: nothing left to level.
        return dem_points, report
    tree = cKDTree(sample_xy)

    # The channel: lines at their width, and the river areas they run in.
    channel_parts = [geometry.buffer(_waterway_width_m(tags, defaults) / 2.0)
                     for geometry, tags in lines]
    centrelines = unary_union([geometry for geometry, _tags in lines])
    for area in areas:
        if area.is_empty:
            continue
        if area.intersects(centrelines):
            channel_parts.append(area)
            report["areas_levelled"] += 1
        else:
            report["areas_without_centreline"] += 1
    channel = unary_union(channel_parts).intersection(patch_m)

    conditioned = elevations.copy()
    locations = shapely.points(grid_xy)
    held = ~np.isnan(fixed_level(grid_xy))
    in_channel = shapely.covers(channel, locations) & ~held
    if in_channel.any():
        _distance, nearest_sample = tree.query(grid_xy[in_channel])
        conditioned[in_channel] = sample_z[nearest_sample]
    # Banks: never below the water beside it; eased to it over the blend.
    blend = float(defaults.river_bank_blend_m)
    if blend > 0:
        near = np.flatnonzero(~in_channel & ~held & shapely.dwithin(channel, locations, blend))
        if near.size:
            distance = shapely.distance(channel, locations[near])
            _d, nearest_sample = tree.query(grid_xy[near])
            level = sample_z[nearest_sample]
            eased = np.where(elevations[near] < level, level,
                             level + (elevations[near] - level) * _smoothstep(distance / blend))
            report["bank_samples_eased"] = int((np.abs(eased - elevations[near]) > 1e-6).sum())
            conditioned[near] = eased
    changed = conditioned - elevations
    report["channel_samples_set"] = int((in_channel & (np.abs(changed) > 1e-6)).sum())
    report["max_lowering_m"] = round(float(max(0.0, -changed.min())), 3)
    report["max_raise_m"] = round(float(max(0.0, changed.max())), 3)

    # Points along the channel, so narrow streams between grid samples follow
    # the profile: centre and both edges of every sample.
    added_xy, added_z = [], []
    for factor in (-1.0, 0.0, 1.0):
        offset = sample_xy + sample_normal * (factor * sample_width / 2.0)[:, None]
        added_xy.append(offset)
        added_z.append(sample_z)
    added_xy = np.concatenate(added_xy)
    added_z = np.concatenate(added_z)
    keep = shapely.covers(inner, shapely.points(added_xy)) & np.isnan(fixed_level(added_xy))
    if keep.any():
        # Drop duplicates and points closer than a decimetre to the grid.
        distance, _index = cKDTree(grid_xy).query(added_xy[keep])
        far = distance > 0.1
        added_xy, added_z = added_xy[keep][far], added_z[keep][far]
        _unique, first = np.unique(np.round(added_xy, 1), axis=0, return_index=True)
        added_xy, added_z = added_xy[np.sort(first)], added_z[np.sort(first)]
    else:
        added_xy, added_z = np.zeros((0, 2)), np.zeros(0)
    report["added_points"] = int(len(added_xy))
    out = [{**point, "elev": float(value)} for point, value in zip(dem_points, conditioned)]
    if len(added_xy):
        lonlat = shapely.get_coordinates(_geometry_to_lonlat(shapely.multipoints(added_xy), origin))
        out.extend({"lon": float(lon), "lat": float(lat), "elev": float(z), "added": True}
                   for (lon, lat), z in zip(lonlat, added_z))
    report["uphill_before_m"] = round(report["uphill_before_m"], 2)
    return out, report
