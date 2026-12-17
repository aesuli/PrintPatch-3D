"""Tunnel and culvert portals: where a hidden way comes out at the surface.

A portal is drawn only at a *mouth*: an end of a tunnel (or culvert) way that
meets a drawn surface way of the same family inside the patch. Ends joining
other tunnel ways, building passages, covered ways and the patch edge are not
mouths.

Every portal is a headwall: piers and a lintel around the opening, with wing
walls falling 1:1 to the ground. The opening is the way's own width (plus the
side clearance for roads and railways) by the family's clear height, so the
portal is in proportion with the road, track or stream that runs through it.
Frame members are never thinner than the printer's minimum wall; a portal
whose opening would print narrower (or, for tunnels, lower) than that is
dropped.

Road, railway and pedestrian tunnels need a hillside. The terrain is searched
inward along the tunnel; where it rises at least half the portal height the
portal is drawn, a hole is cut behind the opening, and, where the DEM is too
coarse to reach the lintel, terrain-coloured backfill closes the slope above
it. On flat ground (an underpass) no portal is drawn. Culverts get a low
headwall across the channel end and a short hole, without backfill.

Portals keep clear of what is around them. Wings stop at buildings and
other drawn surfaces; a hole running into a building, or walls standing
mostly on other roads, railways or water, drop the portal. Backfill keeps
off buildings and drawn surfaces except over the hole, and never takes the
place of a road, railway or water insert.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .geo import EARTH_RADIUS_M, BBoxMetrics, lonlat_to_m
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings

PEDESTRIAN_HIGHWAYS = {
    "footway", "path", "steps", "pedestrian", "cycleway", "bridleway",
}
# Ways tagged as running under a building or roof: the building is the
# portal, and a frame would only stand inside it.
_PASSAGE_TUNNELS = {"building_passage", "covered"}
# How high, as a share of the portal height, the terrain must rise behind a
# tunnel mouth for the portal to read as entering a hillside.
COVER_FRACTION = 0.5
# Share of a headwall footprint that may lie on other drawn surfaces.
OBSTACLE_SHARE = 0.25
# Backfill stays this far below the terrain where it is not needed, so the
# union with the terrain never meets it face to face.
_HIDDEN_DEPTH_M = 0.3


@dataclass
class Mouth:
    family: str          # road | railway | water
    kind: str            # road | pedestrian | railway | culvert
    point: tuple[float, float]   # metric, from the patch origin
    inward: tuple[float, float]  # unit vector into the tunnel
    opening_m: float
    clear_m: float
    recess_m: float      # top of the way below the DEM
    name: str | None = None


@dataclass
class PortalBuild:
    headwalls: list = field(default_factory=list)
    backfills: list = field(default_factory=list)
    cutters: list = field(default_factory=list)
    report: dict = field(default_factory=dict)


def empty_portal_report() -> dict:
    return {
        "mouths": 0,
        "portals": {"road": 0, "pedestrian": 0, "railway": 0, "culvert": 0},
        "merged_mouths": 0,
        "backfills": 0,
        "omitted": {},
        "not_mouths": {"joint": 0, "dead_end": 0, "passage": 0, "patch_edge": 0},
    }


def _omit(report: dict, reason: str) -> None:
    report["omitted"][reason] = report["omitted"].get(reason, 0) + 1


def _way_state(tags: dict) -> tuple[str | None, str]:
    """Return (family, state); state is surface, tunnel, passage or other."""
    from .features import _SURFACE_RAILWAY_TYPES, _SURFACE_WATERWAY_TYPES, _is_surface_water, _railway_omission_reason, _road_vertical_kind

    tunnel = str(tags.get("tunnel", "")).strip().lower()
    covered = str(tags.get("covered", "")).strip().lower() not in ("", "no")
    passage = tunnel in _PASSAGE_TUNNELS or covered
    if tags.get("highway"):
        kind = _road_vertical_kind(tags)
        if kind == "tunnel":
            return "road", "passage" if passage else "tunnel"
        if kind in ("surface", "bridge"):
            return "road", "passage" if covered else "surface"
        return "road", "other"
    railway = tags.get("railway")
    if railway in _SURFACE_RAILWAY_TYPES:
        reason = _railway_omission_reason(tags)
        if reason in (None, "bridge"):
            return "railway", "surface"
        if reason == "tunnel":
            return "railway", "passage" if passage else "tunnel"
        return "railway", "passage" if covered else "other"
    if tags.get("waterway") in _SURFACE_WATERWAY_TYPES:
        if tunnel not in ("", "no") or tags.get("location") in (
            "underground", "underwater"
        ):
            return "water", "passage" if passage else "tunnel"
        if covered:
            return "water", "passage"
        return "water", "surface" if _is_surface_water(tags) else "other"
    return None, "other"


def _lines(geometry: dict):
    from shapely.geometry import LineString, MultiLineString, shape

    try:
        line = shape(geometry)
    except Exception as exc:
        record("portals", exc)
        return []
    if isinstance(line, LineString):
        return [line]
    if isinstance(line, MultiLineString):
        return list(line.geoms)
    return []


def _key(lon: float, lat: float) -> tuple[float, float]:
    return (round(float(lon), 7), round(float(lat), 7))


def find_mouths(
    features, bbox: BBoxMetrics, defaults: MeshSettings, *,
    include_roads: bool = True, include_railways: bool = True,
    include_water: bool = True, report: dict | None = None,
) -> list[Mouth]:
    """Return the tunnel and culvert ends that meet a drawn surface way."""
    from shapely.geometry import LineString

    from .features import _railway_width_m, _road_width_m, _waterway_width_m
    from .geo import _origin
    from .parts import _feature_geometry, _feature_tags

    report = report if report is not None else empty_portal_report()
    enabled = {
        "road": include_roads and bool(defaults.tunnel_road_portals),
        "pedestrian": include_roads and bool(
            defaults.tunnel_pedestrian_portals
        ),
        "railway": include_railways and bool(
            defaults.tunnel_railway_portals
        ),
        "culvert": include_water and bool(
            defaults.tunnel_culvert_portals
        ),
    }
    states = []
    index: dict[tuple[float, float], list[tuple[int, str, str]]] = {}
    for number, feature in enumerate(features):
        family, state = _way_state(_feature_tags(feature))
        states.append((family, state))
        if family is None:
            continue
        for line in _lines(_feature_geometry(feature)):
            for lon, lat, *_ in line.coords:
                index.setdefault(_key(lon, lat), []).append(
                    (number, family, state)
                )

    origin = _origin(bbox)
    side_clearance = float(defaults.tunnel_side_clearance_m)
    mouths = []
    for number, feature in enumerate(features):
        family, state = states[number]
        if state != "tunnel":
            continue
        tags = _feature_tags(feature)
        if family == "road":
            kind = (
                "pedestrian" if tags.get("highway") in PEDESTRIAN_HIGHWAYS
                else "road"
            )
        else:
            kind = "railway" if family == "railway" else "culvert"
        if not enabled[kind]:
            continue
        for line in _lines(_feature_geometry(feature)):
            coordinates = list(line.coords)
            if len(coordinates) < 2:
                continue
            metric = LineString([
                lonlat_to_m(lon, lat, origin) for lon, lat, *_ in coordinates
            ])
            if metric.length <= 1e-6:
                continue
            for at_start in (True, False):
                lon, lat = coordinates[0 if at_start else -1][:2]
                others = [
                    entry for entry in index.get(_key(lon, lat), [])
                    if entry[0] != number and entry[1] == family
                ]
                if not (bbox.west < lon < bbox.east
                        and bbox.south < lat < bbox.north):
                    report["not_mouths"]["patch_edge"] += 1
                    continue
                if not any(entry[2] == "surface" for entry in others):
                    reason = (
                        "passage" if any(e[2] == "passage" for e in others)
                        else "joint" if others else "dead_end"
                    )
                    report["not_mouths"][reason] += 1
                    continue
                # Direction from a point some metres in, so a short first
                # segment does not swing the portal.
                along = min(10.0, metric.length / 2.0)
                start = metric.interpolate(0.0 if at_start else metric.length)
                inner = metric.interpolate(
                    along if at_start else metric.length - along
                )
                dx, dy = inner.x - start.x, inner.y - start.y
                length = math.hypot(dx, dy)
                if length <= 1e-9:
                    continue
                if family == "road":
                    width = _road_width_m(tags, defaults)
                    opening = width + 2.0 * side_clearance
                    clear = float(defaults.tunnel_pedestrian_clear_height_m if kind == "pedestrian"
                                  else defaults.tunnel_road_clear_height_m)
                    recess = float(defaults.road_recess_m)
                elif family == "railway":
                    opening = _railway_width_m(tags, defaults) + 2.0 * side_clearance
                    clear = float(defaults.tunnel_railway_clear_height_m)
                    recess = max(0.0, -float(defaults.railway_offset_m))
                else:
                    opening = _waterway_width_m(tags, defaults)
                    # Culverts are about twice as wide as high; the setting
                    # is the least clear height.
                    clear = max(
                        float(defaults.culvert_clear_height_m),
                        opening / 2.0,
                    )
                    recess = float(defaults.flowing_water_recess_m)
                mouths.append(Mouth(
                    family=family, kind=kind,
                    point=(start.x, start.y),
                    inward=(dx / length, dy / length),
                    opening_m=opening, clear_m=clear, recess_m=recess,
                    name=tags.get("name"),
                ))
    report["mouths"] += len(mouths)
    return mouths


def _clusters(mouths: list[Mouth], side_m: float) -> list[list[Mouth]]:
    """Group mouths of one family that would share a headwall."""
    root = list(range(len(mouths)))

    def find(item: int) -> int:
        while root[item] != item:
            root[item] = root[root[item]]
            item = root[item]
        return item

    for first in range(len(mouths)):
        for second in range(first + 1, len(mouths)):
            a, b = mouths[first], mouths[second]
            if a.family != b.family:
                continue
            if a.inward[0] * b.inward[0] + a.inward[1] * b.inward[1] < 0.7:
                continue
            reach = (a.opening_m + b.opening_m) / 2.0 + 2.0 * side_m
            if math.dist(a.point, b.point) <= reach:
                root[find(second)] = find(first)
    groups: dict[int, list[Mouth]] = {}
    for item, mouth in enumerate(mouths):
        groups.setdefault(find(item), []).append(mouth)
    return list(groups.values())


def _local_frame(cluster: list[Mouth]):
    ux = sum(m.inward[0] for m in cluster)
    uy = sum(m.inward[1] for m in cluster)
    norm = math.hypot(ux, uy) or 1.0
    u = np.array([ux / norm, uy / norm])
    n = np.array([u[1], -u[0]])
    centre = np.mean([m.point for m in cluster], axis=0)
    # The front face sits at the most outward mouth.
    front = min(float(np.dot(np.asarray(m.point) - centre, u)) for m in cluster)
    return centre + u * front, u, n


def _heightfield_solid(us, vs, top, bottom: float, to_world) -> trimesh.Trimesh:
    """Closed solid between a grid top surface and a flat bottom."""
    nu, nv = len(us), len(vs)
    grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
    xy = to_world(grid_u.ravel(), grid_v.ravel())
    top_vertices = np.column_stack([xy, np.asarray(top).ravel()])
    bottom_vertices = np.column_stack([xy, np.full(nu * nv, bottom)])
    vertices = np.vstack([top_vertices, bottom_vertices])
    offset = nu * nv

    def vid(i, j):
        return i * nv + j

    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            faces += [(a, b, c), (a, c, d)]
            faces += [(a + offset, c + offset, b + offset),
                      (a + offset, d + offset, c + offset)]
    ring = (
        [vid(i, 0) for i in range(nu)]
        + [vid(nu - 1, j) for j in range(1, nv)]
        + [vid(i, nv - 1) for i in range(nu - 2, -1, -1)]
        + [vid(0, j) for j in range(nv - 2, 0, -1)]
    )
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        faces += [(a, a + offset, b + offset), (a, b + offset, b)]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    return mesh


def build_portals(
    mouths: list[Mouth], bbox: BBoxMetrics, surface_dem: list[dict],
    min_elev: float, scale: float, defaults: MeshSettings, *,
    buildings=None, surfaces=None, report: dict | None = None,
) -> PortalBuild:
    """Build headwalls, backfills and hole cutters for the given mouths.

    ``buildings`` and ``surfaces`` are lon/lat Shapely geometries: building
    footprints, and the drawn roads, sidewalks, railways and water.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import transform, unary_union

    from .dem import _triangulated_dem_interpolator
    from .geo import _origin
    from .parts import PART_COLORS

    result = PortalBuild(report=report if report is not None else empty_portal_report())
    report = result.report
    if not mouths or not surface_dem:
        return result
    origin = _origin(bbox)
    minimum = float(defaults.minimum_wall_m or 0.0)
    side = max(float(defaults.tunnel_side_frame_m), minimum)
    # The lintel's depth is a vertical thickness bridging the opening: half
    # the minimum wall (a few layers) prints, where piers need a full wall.
    band = max(float(defaults.tunnel_top_frame_m), minimum / 2.0)
    thickness = max(float(defaults.tunnel_headwall_thickness_m), minimum)
    culvert_frame = max(float(defaults.culvert_frame_m), minimum)
    embed = float(defaults.tunnel_foundation_embed_m)
    search = float(defaults.tunnel_cover_search_m)
    backfill_on = bool(defaults.tunnel_backfill)

    # Drop what would print below the minimum: the opening must be at least
    # one minimum wall wide, and a tunnel's at least one high.
    printable = []
    for mouth in mouths:
        if mouth.opening_m < minimum or (
            mouth.kind != "culvert" and mouth.clear_m < minimum
        ):
            _omit(report, "too_small")
        else:
            printable.append(mouth)

    elevation = _triangulated_dem_interpolator(origin, surface_dem)
    lon_factor = 1.0 / (EARTH_RADIUS_M * math.cos(math.radians(origin[1])))

    def terrain(x, y) -> float:
        return elevation(
            origin[0] + math.degrees(x * lon_factor),
            origin[1] + math.degrees(y / EARTH_RADIUS_M),
        ) - min_elev

    def to_metric(geometry):
        if geometry is None or geometry.is_empty:
            return None
        return transform(lambda lon, lat, z=None: lonlat_to_m(lon, lat, origin), geometry)

    patch = Polygon([
        lonlat_to_m(lon, lat, origin)
        for lon, lat in ((bbox.west, bbox.south), (bbox.east, bbox.south),
                         (bbox.east, bbox.north), (bbox.west, bbox.north))
    ])
    building_m = to_metric(buildings)
    surface_m = to_metric(surfaces)
    clearance = 0.5 + float(
        defaults.assembly_horizontal_gap_mm or 0.0
    ) / max(scale, 1e-9)
    keep_off = [g.buffer(clearance) for g in (building_m, surface_m) if g is not None]
    keep_off = unary_union(keep_off) if keep_off else None
    blocked = None
    if keep_off is not None:
        from shapely.prepared import prep

        blocked = prep(keep_off)

    for cluster in _clusters(printable, side):
        culvert = cluster[0].kind == "culvert"
        frame = culvert_frame if culvert else side
        top_band = (
            max(float(defaults.culvert_frame_m), minimum / 2.0)
            if culvert else band
        )
        depth = culvert_frame if culvert else thickness
        origin_xy, u, n = _local_frame(cluster)

        def world(us, vs):
            us = np.asarray(us, dtype=float)
            vs = np.asarray(vs, dtype=float)
            return np.column_stack([
                origin_xy[0] + u[0] * us + n[0] * vs,
                origin_xy[1] + u[1] * us + n[1] * vs,
            ])

        def ground(uu, vv) -> float:
            x, y = world([uu], [vv])[0]
            return terrain(x, y)

        # Openings across the headwall; neighbours closer than a pier merge.
        spans = []
        for mouth in cluster:
            v = float(np.dot(np.asarray(mouth.point) - origin_xy, n))
            a, b = v - mouth.opening_m / 2.0, v + mouth.opening_m / 2.0
            floor = min(ground(0.0, s) for s in (a, v, b)) - mouth.recess_m
            spans.append([a, b, floor, mouth.clear_m])
        spans.sort()
        merged = [spans[0]]
        for span in spans[1:]:
            last = merged[-1]
            if span[0] - last[1] < frame:
                last[1] = max(last[1], span[1])
                last[2] = min(last[2], span[2])
                last[3] = max(last[3], span[3])
            else:
                merged.append(span)
        report["merged_mouths"] += len(cluster) - 1
        lintel = max(floor + clear for _a, _b, floor, clear in merged)
        if culvert:
            # The channel is recessed; the lintel stays above the bank.
            lintel = max(lintel, max(ground(0.0, a) for a, *_ in merged),
                         max(ground(0.0, b) for _a, b, *_ in merged))
        top = lintel + top_band
        base = min(floor for _a, _b, floor, _c in merged)
        left = merged[0][0] - frame
        right = merged[-1][1] + frame
        height = top - base

        def sunk(vv: float) -> float:
            """Lowest ground under the headwall's thickness at ``vv``."""
            return min(ground(0.0, vv), ground(depth, vv))

        def wing(edge: float, outward: float) -> float:
            """Run of a 1:1 wing from the top until it meets the ground.

            A wing retains the slope beside the opening; where the ground
            falls below the floor there is nothing to retain, so it ends. It
            also ends at a building or another drawn surface.
            """
            from shapely.geometry import LineString

            step = max(0.25, height / 12.0)
            run = 0.0
            while run < height:
                beside = sunk(edge + outward * (run + step / 2.0))
                if top - run <= beside or beside < base:
                    return run
                if blocked is not None and blocked.intersects(LineString(world(
                    [0.0, depth], [edge + outward * (run + step)] * 2
                ))):
                    return run
                run += step
            return height

        wing_left = wing(left, -1.0)
        wing_right = wing(right, 1.0)
        hole = max(max(b - a for a, b, *_ in merged), 2.0 * minimum)
        outer_left, outer_right = left - wing_left, right + wing_right

        headwall_m = Polygon(world(
            [0.0, 0.0, depth, depth], [outer_left, outer_right, outer_right, outer_left]
        ))
        holes_m = unary_union([
            Polygon(world([0.0, 0.0, depth + hole, depth + hole], [a, b, b, a]))
            for a, b, *_ in merged
        ])
        if not patch.contains(headwall_m.union(holes_m)):
            _omit(report, "patch_edge")
            continue
        # Piers may meet a building (it wins the overlap, and the portal
        # reads as set between buildings); the hole may not run into one.
        if building_m is not None and (
            building_m.intersection(holes_m).area > 0.1 * holes_m.area
        ):
            _omit(report, "building")
            continue
        walls_m = headwall_m.difference(holes_m)
        if surface_m is not None and walls_m.area > 0 and (
            surface_m.intersection(walls_m).area > OBSTACLE_SHARE * walls_m.area
        ):
            _omit(report, "obstacle")
            continue

        cover_end = None
        if not culvert:
            # Search inward for the hillside the tunnel enters.
            step = max(0.5, min(2.0, (top - base) / 4.0))
            across = np.linspace(left, right, 5)
            peak_u, peak_z = None, -math.inf
            uu = depth
            while uu <= search + 1e-9:
                # The median across: on a cross-slope one side never rises,
                # while an underpass is flat right across.
                level = float(np.median([ground(uu, vv) for vv in across]))
                if level >= top:
                    cover_end = uu
                    break
                if level > peak_z:
                    peak_u, peak_z = uu, level
                uu += step
            if cover_end is None:
                if peak_u is None or peak_z < base + COVER_FRACTION * (top - base):
                    _omit(report, "flat_ground")
                    continue
                cover_end = peak_u

        # The underside follows the ground (less the embedding), so no face
        # below the wings stands exposed where the ground falls away.
        cell = max(0.25, min(1.0, height / 8.0))
        profile_v = np.linspace(
            outer_left, outer_right,
            max(2, int(math.ceil((outer_right - outer_left) / cell)) + 1),
        )
        profile_z = [min(sunk(vv) - embed, top - top_band) for vv in profile_v]
        bottom = min(min(profile_z), base - embed)

        # Headwall: outline in (across, height) with the openings cut out,
        # carried through its thickness.
        outline = Polygon(
            [(outer_left, top - wing_left), (left, top), (right, top),
             (outer_right, top - wing_right)]
            + [(vv, min(zz, top - wing_right if vv == outer_right
                        else top - wing_left if vv == outer_left else zz))
               for vv, zz in reversed(list(zip(profile_v, profile_z)))]
        ).buffer(0)
        for a, b, _floor, _clear in merged:
            outline = outline.difference(box(a, bottom - 1.0, b, lintel))
        pieces = getattr(outline, "geoms", [outline])
        walls = []
        for piece in pieces:
            if piece.area <= 1e-6:
                continue
            solid = trimesh.creation.extrude_polygon(piece, depth)
            matrix = np.eye(4)
            matrix[:3, 0] = (n[0], n[1], 0.0)
            matrix[:3, 1] = (0.0, 0.0, 1.0)
            matrix[:3, 2] = (u[0], u[1], 0.0)
            matrix[:3, 3] = (origin_xy[0], origin_xy[1], 0.0)
            solid.apply_transform(matrix)
            solid.fix_normals()
            walls.append(solid)
        if not walls:
            continue
        headwall = trimesh.util.concatenate(walls)
        headwall.visual.face_colors = PART_COLORS["structure"]
        headwall.metadata.update({
            "semantic_class": "culvert_portal" if culvert else "tunnel_portal",
            "family": cluster[0].family, "kind": cluster[0].kind,
            "mouths": len(cluster), "openings": len(merged),
            "opening_width_m": max(b - a for a, b, *_ in merged),
            "lintel_z_m": lintel, "top_z_m": top, "floor_z_m": base,
            "cover_end_m": cover_end,
        })
        headwall.apply_scale(scale)
        result.headwalls.append(headwall)
        report["portals"][cluster[0].kind] += 1

        # The hole behind each opening, cut from the ground.
        for a, b, floor, _clear in merged:
            cutter = trimesh.creation.box(extents=(b - a, depth + hole, lintel - floor))
            matrix = np.eye(4)
            matrix[:3, 0] = (n[0], n[1], 0.0)
            matrix[:3, 1] = (u[0], u[1], 0.0)
            matrix[:3, 2] = (0.0, 0.0, 1.0)
            centre = world([(depth + hole) / 2.0 - 0.01], [(a + b) / 2.0])[0]
            matrix[:3, 3] = (centre[0], centre[1], (lintel + floor) / 2.0)
            cutter.apply_transform(matrix)
            cutter.fix_normals()
            cutter.apply_scale(scale)
            result.cutters.append(cutter)

        if culvert or not backfill_on:
            continue
        # Backfill: the least ground that covers the hole. A flat top at the
        # headwall's top over the hole and its roof, then 1:1 slopes down to
        # the terrain at the sides and the back.
        height = top - base
        end = depth + hole + top_band
        # A quarter of the minimum wall (about 0.2 mm printed): the edges of
        # the fill do not step visibly.
        cell = min(2.0, max(0.25, minimum / 4.0 if minimum > 0 else 0.5))
        # Room for the side slopes to come down to falling ground.
        us = np.arange(depth / 2.0, end + 2.0 * height + cell, cell)
        vs = np.arange(left - 2.0 * height, right + 2.0 * height + cell, cell)
        grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
        shape_top = (
            top
            - np.maximum(0.0, np.maximum(left - grid_v, grid_v - right))
            - np.maximum(0.0, grid_u - end)
        )
        xy = world(grid_u.ravel(), grid_v.ravel())
        ground_z = np.array([terrain(x, y) for x, y in xy]).reshape(grid_u.shape)
        # Beside the portal the fill starts behind the headwall and widens
        # 1:1 going back; outside that it falls 3:1. Where the ground falls
        # below the floor there is no hillside to rebuild: the fill thins by
        # a metre for each metre the ground drops. Both keep its edges
        # sloping, never standing as a cliff on a cross-slope.
        splay = np.maximum(0.0, grid_u - depth)
        beyond = np.maximum(0.0, np.maximum(
            grid_v - (outer_right + splay), (outer_left - splay) - grid_v
        ))
        shape_top = shape_top - 2.0 * beyond
        fill_depth = np.minimum(
            shape_top - ground_z,
            height - np.maximum(0.0, base - ground_z),
        )
        shape_top = np.where(fill_depth > 0.0, ground_z + fill_depth, ground_z - 1.0)
        if float(np.max(shape_top - ground_z)) <= 0.05:
            continue
        top_z = np.maximum(shape_top, ground_z - _HIDDEN_DEPTH_M)
        floor_z = min(bottom, float(ground_z.min()) - 2.0 * _HIDDEN_DEPTH_M)
        fill = _heightfield_solid(us, vs, top_z, floor_z, world)
        region = Polygon(world(
            [us[0], us[0], us[-1], us[-1]], [vs[0], vs[-1], vs[-1], vs[0]]
        )).intersection(patch)
        if keep_off is not None:
            # Over the hole the fill is the tunnel roof, and may cross the
            # way's own end; elsewhere it keeps off buildings and surfaces.
            roof = Polygon(world([0.0, 0.0, end, end], [left, right, right, left]))
            region = region.difference(keep_off.difference(roof))
        region = region.buffer(0)
        if region.is_empty or region.area <= 1e-6:
            continue
        prisms = [
            trimesh.creation.extrude_polygon(piece, top - floor_z + 2.0)
            for piece in getattr(region, "geoms", [region])
            if piece.geom_type == "Polygon" and piece.area > 1e-6
        ]
        if not prisms:
            continue
        prism = trimesh.util.concatenate(prisms)
        prism.apply_translation((0.0, 0.0, floor_z - 1.0))
        try:
            fill = trimesh.boolean.intersection([fill, prism], engine="manifold")
        except Exception as exc:
            record("portals", exc)
            continue
        if fill.is_empty or fill.volume <= 1e-6:
            continue
        fill.visual.face_colors = PART_COLORS["terrain"]
        fill.metadata["semantic_class"] = "portal_backfill"
        fill.apply_scale(scale)
        result.backfills.append(fill)
        report["backfills"] += 1
    return result


def merge_portal_ground(parts: list, backfills: list, cutters: list):
    """Add backfill to the terrain and cut the holes behind the openings."""
    from .parts import PART_COLORS

    if not backfills and not cutters:
        return parts, 0
    terrain_colour = tuple(PART_COLORS["terrain"])

    def is_terrain(part) -> bool:
        colours = np.unique(np.asarray(part.visual.face_colors, dtype=np.uint8), axis=0)
        return len(colours) == 1 and tuple(int(v) for v in colours[0]) == terrain_colour

    def overlaps(first, second) -> bool:
        return bool(np.all(
            np.minimum(first.bounds[1], second.bounds[1])
            - np.maximum(first.bounds[0], second.bounds[0]) > 1e-9
        ))

    # Fill never takes the place of a road, railway or water insert: those
    # run on into the hole, below the fill that roofs it.
    from .parts import LANDCOVER_PARTS

    insert_colours = {
        tuple(PART_COLORS[name])
        for name in ("road", "sidewalk", "railway", "water", *LANDCOVER_PARTS)
    }

    def colour_of(part):
        colours = np.unique(np.asarray(part.visual.face_colors, dtype=np.uint8), axis=0)
        return tuple(int(v) for v in colours[0]) if len(colours) == 1 else None

    inserts = [part for part in parts if colour_of(part) in insert_colours]
    trimmed = []
    for fill in backfills:
        under = [part for part in inserts if overlaps(part, fill)]
        if under:
            try:
                fill = trimesh.boolean.difference([fill, *under], engine="manifold")
            except Exception as exc:
                record("portals", exc, outcome=FALLBACK)
        if not fill.is_empty:
            trimmed.append(fill)
    backfills = trimmed

    merged = 0
    resolved = []
    pending_fill = list(backfills)
    for part in parts:
        if not is_terrain(part):
            resolved.append(part)
            continue
        fills = [fill for fill in pending_fill if overlaps(part, fill)]
        holes = [cutter for cutter in cutters if overlaps(part, cutter)]
        if not fills and not holes:
            resolved.append(part)
            continue
        target = part.copy()
        target.fix_normals(multibody=True)
        if not target.is_volume:
            resolved.append(part)
            continue
        try:
            if fills:
                target = trimesh.boolean.union([target, *fills], engine="manifold")
                used = {id(fill) for fill in fills}
                pending_fill = [f for f in pending_fill if id(f) not in used]
            if holes:
                target = trimesh.boolean.difference([target, *holes], engine="manifold")
        except Exception as exc:
            record("portals", exc, outcome=FALLBACK)
            resolved.append(part)
            continue
        if target.is_empty:
            continue
        target.fix_normals(multibody=True)
        target.visual.face_colors = PART_COLORS["terrain"]
        resolved.append(target)
        merged += 1
    # Backfill over no terrain part (terrain layer off) is not drawn.
    return resolved, merged
