"""Terrain breaklines.

The DEM (30 m source) smears any step over a cell or two each side. Mapped
lines put it back where it is:

* **Steps** (``natural=cliff``, ``barrier=retaining_wall``,
  ``man_made=embankment``): the drop the DEM smears across the line is moved
  to it. Each side's ground is continued to the line with its own slope
  (read between the reach and twice the reach), level when another line is
  within reach on that side (a terrace); the step is the difference the
  slopes do not explain, so a wall on an even hillside gets none and a cliff
  gets its whole drop. A side's value at the line stays between the DEM's
  own value there and the far value: relief is moved, never invented. The low side is each sample's own where the DEM
  shows a clear drop there, else the whole line's (OSM's low side on the
  right only when the line shows none). A mapped ``height`` larger than the
  step lowers the low side at the line. Pairs of points just either side of
  the line make the face near vertical.
* **Earthworks** (``embankment=*`` / ``cutting=*`` on roads and railways):
  the way keeps the DEM height at its centre, flat across its width; the
  ground beside it falls (embankment) or rises (cutting) at the side slope
  until it meets the DEM.

Where two lines are closer than twice the reach (terraced walls), each one's
reach on that side is cut to half the distance between them.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry_errors import record

STEP_KINDS = ("cliffs", "retaining_walls", "embankments")
_EPSILON_M = 0.25  # half the width of a step's face, real metres
_CLEAR_DROP_M = 0.5  # a sample's own drop decides its low side above this


def step_kind(tags) -> str | None:
    """The breakline kind of a one-sided step."""
    from .scene import barrier_type

    if tags.get("natural") == "cliff":
        return "cliffs"
    if barrier_type(tags) == "retaining_wall":
        return "retaining_walls"
    if tags.get("man_made") == "embankment":
        return "embankments"
    return None


def earthwork_sides(tags) -> tuple[str, tuple[int, ...]] | None:
    """``("embankment" | "cutting", sides)`` of a road or railway; side +1
    is the left of the way, -1 its right."""
    if not (tags.get("highway") or tags.get("railway")):
        return None
    if tags.get("bridge") not in (None, "", "no") or tags.get("tunnel") not in (None, "", "no"):
        return None
    for kind in ("embankment", "cutting"):
        value = str(tags.get(kind, "no")).lower()
        if value in ("yes", "both"):
            return kind, (1, -1)
        if value == "left":
            return kind, (1,)
        if value == "right":
            return kind, (-1,)
    return None


def _lines(geometry):
    if geometry.geom_type == "LineString":
        return [geometry]
    if geometry.geom_type == "MultiLineString":
        return list(geometry.geoms)
    if geometry.geom_type == "Polygon":
        return [geometry.exterior]
    if geometry.geom_type == "MultiPolygon":
        return [polygon.exterior for polygon in geometry.geoms]
    return []


def step_lines_m(scene, defaults, origin):
    """The enabled step breaklines as one metric geometry (or ``None``):
    building pads do not level or blend across them."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from .geo import _geometry_to_metric

    lines = []
    for feature in scene.features:
        kind = step_kind(feature.tags)
        if kind is None or not getattr(defaults, f"breaklines_{kind}"):
            continue
        try:
            lines.extend(_lines(_geometry_to_metric(shape(feature.geometry), origin)))
        except Exception as exc:
            record("breaklines", exc, feature)
            continue
    return unary_union(lines) if lines else None


def _sample_line(line, step_m: float):
    """Points every ``step_m`` along a metric line, with unit left normals."""
    coords = np.asarray(line.coords)[:, :2]
    points, normals = [], []
    for a, b in zip(coords, coords[1:]):
        length = float(np.hypot(*(b - a)))
        if length <= 1e-9:
            continue
        normal = np.array([-(b - a)[1], (b - a)[0]]) / length
        count = max(1, math.ceil(length / step_m))
        for k in range(count):
            points.append(a + (b - a) * (k + 0.5) / count)
            normals.append(normal)
    return np.asarray(points).reshape(-1, 2), np.asarray(normals).reshape(-1, 2)


def condition_dem_to_breaklines(bbox, dem_points, scene, defaults) -> tuple[list[dict], dict]:
    """Sharpen the DEM at mapped steps and earthworks."""
    import shapely
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import cKDTree
    from shapely.geometry import box, shape

    from .geo import feature_step_m, lonlat_to_m
    from .measurements import parse_osm_length
    from .features import _railway_width_m, _road_width_m
    from .geo import _geometry_to_lonlat, _geometry_to_metric, _origin

    report = {
        "lines": {}, "samples": 0, "max_step_m": 0.0, "median_step_m": 0.0, "height_tags_used": 0,
        "reach_narrowed": 0, "grid_samples_changed": 0, "added_points": 0,
    }
    enabled = {kind for kind in (*STEP_KINDS, "earthworks") if getattr(defaults, f"breaklines_{kind}")}
    if not enabled or not dem_points:
        return dem_points, report
    reach_m = float(defaults.breakline_reach_m)
    slope = math.tan(math.radians(float(defaults.earthwork_slope_deg)))
    step_m = feature_step_m(bbox, max(1.0, min(5.0, float(bbox.dem_res_m) / 4.0)))
    origin = _origin(bbox)
    patch_m = _geometry_to_metric(box(bbox.west, bbox.south, bbox.east, bbox.north), origin)
    inner = patch_m.buffer(-1.0)

    # (points, normals, kind, extra) per line; extra = mapped height or
    # (earthwork kind, sides, half width).
    entries = []
    for feature in scene.features:
        tags = feature.tags
        kind = step_kind(tags)
        earthwork = earthwork_sides(tags) if kind is None else None
        if kind is None and earthwork is None:
            continue
        family = kind or "earthworks"
        if family not in enabled:
            continue
        try:
            geometry = _geometry_to_metric(shape(feature.geometry), origin)
        except Exception as exc:
            record("breaklines", exc, feature)
            continue
        for line in _lines(geometry):
            clipped = line.intersection(inner)
            for part in _lines(clipped) if not clipped.is_empty else []:
                points, normals = _sample_line(part, step_m)
                if not len(points):
                    continue
                if kind is not None:
                    extra = parse_osm_length(tags.get("height"))
                else:
                    width = (_road_width_m(tags, defaults) if tags.get("highway")
                             else _railway_width_m(tags, defaults))
                    extra = (earthwork[0], earthwork[1], width / 2.0)
                entries.append((points, normals, family, extra))
                report["lines"][family] = report["lines"].get(family, 0) + 1
    if not entries:
        return dem_points, report

    grid_xy = np.asarray([lonlat_to_m(p["lon"], p["lat"], origin) for p in dem_points])
    elevations = np.asarray([float(p["elev"]) for p in dem_points])
    linear = LinearNDInterpolator(grid_xy, elevations)
    nearest = NearestNDInterpolator(grid_xy, elevations)

    def dem(points):
        values = linear(points)
        missing = np.isnan(values)
        if missing.any():
            values[missing] = nearest(points[missing])
        return values

    all_points = np.concatenate([entry[0] for entry in entries])
    owner = np.concatenate([np.full(len(entry[0]), index) for index, entry in enumerate(entries)])
    tree = cKDTree(all_points)

    def side_reach(points, normals, index, side):
        """Reach on one side, cut to half the way to another line ahead."""
        reach = np.full(len(points), reach_m)
        for k, (point, normal) in enumerate(zip(points, normals)):
            for j in tree.query_ball_point(point, reach_m):
                if owner[j] == index:
                    continue
                offset = all_points[j] - point
                ahead = float(offset @ normal) * side
                lateral = abs(float(offset[0] * normal[1] - offset[1] * normal[0]))
                if ahead > 0 and lateral < ahead:
                    reach[k] = min(reach[k], ahead / 2.0)
        return reach

    # Per line sample: (left value at the line, right value at the line,
    # left far value, right far value, left reach, right reach).
    profiles, steps = [], []
    added_xy, added_z = [], []
    for index, (points, normals, family, extra) in enumerate(entries):
        reach = {side: side_reach(points, normals, index, side) for side in (1, -1)}
        report["reach_narrowed"] += int(sum((r < reach_m - 1e-9).sum() for r in reach.values()))
        far = {side: dem(points + normals * (side * reach[side])[:, None]) for side in (1, -1)}
        near = {side: far[side].copy() for side in (1, -1)}
        if family != "earthworks":
            # Each side's ground continued to the line: its slope from twice
            # the reach to the reach, or level where another line is ahead
            # (a terrace). The step is what the slopes do not explain.
            # Never past what the DEM shows: between its value at the line
            # and the far value, so sharpening only moves the smeared value.
            at_line = dem(points)
            for side in (1, -1):
                beyond = dem(points + normals * (side * 2.0 * reach[side])[:, None])
                terrace = reach[side] < reach_m - 1e-9
                continued = np.where(terrace, far[side], 2.0 * far[side] - beyond)
                near[side] = np.clip(continued, np.minimum(at_line, far[side]), np.maximum(at_line, far[side]))
            # The high side at each sample: where the DEM shows a clear drop,
            # its own; elsewhere the whole line's, and OSM's convention (low
            # side on the right) when the line shows none.
            difference = near[1] - near[-1]
            overall = 1 if difference.sum() >= 0 else -1
            high = np.where(np.abs(difference) > _CLEAR_DROP_M, np.sign(difference), overall).astype(int)
            top = np.where(high == 1, near[1], near[-1])
            foot = np.where(high == 1, near[-1], near[1])
            step = top - foot
            level = step < 0  # locally no step: both sides meet
            middle = (top + foot) / 2.0
            top, foot = np.where(level, middle, top), np.where(level, middle, foot)
            step = np.maximum(step, 0.0)
            mapped = extra or 0.0
            if mapped > 0 and np.any(step < mapped):
                report["height_tags_used"] += 1
                foot = top - np.maximum(step, mapped)
                step = top - foot
            near[1] = np.where(high == 1, top, foot)
            near[-1] = np.where(high == 1, foot, top)
            report["max_step_m"] = max(report["max_step_m"], float(step.max()))
            steps.append(step)
            for side in (1, -1):
                added_xy.append(points + normals * (side * _EPSILON_M))
                added_z.append(near[side])
        else:
            kind, sides, half = extra
            centre = dem(points)
            for side in (1, -1):
                near[side] = centre
            report["max_step_m"] = max(report["max_step_m"], float(np.abs(
                np.concatenate([far[s] - centre for s in sides])).max()))
            for factor in (-1.0, 0.0, 1.0):
                added_xy.append(points + normals * (factor * half))
                added_z.append(centre)
        profiles.append((near, far, reach, family, extra))
    report["samples"] = int(len(all_points))

    # Grid samples within reach take the profile of the nearest line sample.
    conditioned = elevations.copy()
    distance, nearest_sample = tree.query(grid_xy, distance_upper_bound=reach_m)
    starts = np.cumsum([0] + [len(entry[0]) for entry in entries])
    for g in np.flatnonzero(np.isfinite(distance)):
        j = int(nearest_sample[g])
        index = int(owner[j])
        k = j - starts[index]
        points, normals = entries[index][0], entries[index][1]
        near, far, reach, family, extra = profiles[index]
        offset = grid_xy[g] - points[k]
        # Beyond a line's ends the ground is left alone.
        if abs(float(offset[0] * normals[k][1] - offset[1] * normals[k][0])) > step_m:
            continue
        across = float(offset @ normals[k])
        side = 1 if across >= 0 else -1
        t = abs(across)
        if family != "earthworks":
            if t >= reach[side][k]:
                continue
            # Straight from the line value to the DEM at the reach.
            weight = t / max(reach[side][k], 1e-9)
            conditioned[g] = near[side][k] + (far[side][k] - near[side][k]) * weight
            if t < 2.0 * _EPSILON_M:
                # A grid sample on the line would bridge the step: a pair
                # across the line beside it keeps the face there.
                foot = grid_xy[g] - normals[k] * across
                for other in (1, -1):
                    added_xy.append((foot + normals[k] * (other * max(_EPSILON_M, t + 0.1)))[None, :])
                    added_z.append(np.array([near[other][k]]))
        else:
            kind, sides, half = extra
            if side not in sides:
                continue
            if t <= half:
                conditioned[g] = near[side][k]
                continue
            if t >= reach[side][k]:
                continue
            # From the way's edge at the side slope down (up) to the ground
            # read at the reach, which the DEM's smear no longer covers.
            run, top, ground = t - half, near[side][k], far[side][k]
            if kind == "embankment" and top > ground:
                conditioned[g] = max(ground, top - run * slope)
            elif kind == "cutting" and top < ground:
                conditioned[g] = min(ground, top + run * slope)
    report["grid_samples_changed"] = int((np.abs(conditioned - elevations) > 1e-6).sum())

    added_xy = np.concatenate(added_xy)
    added_z = np.concatenate(added_z)
    keep = shapely.covers(inner, shapely.points(added_xy))
    added_xy, added_z = added_xy[keep], added_z[keep]
    if len(added_xy):
        distance, _index = cKDTree(grid_xy).query(added_xy)
        far_enough = distance > 0.1
        added_xy, added_z = added_xy[far_enough], added_z[far_enough]
    report["added_points"] = int(len(added_xy))
    report["max_step_m"] = round(report["max_step_m"], 2)
    if steps:
        every = np.concatenate(steps)
        report["median_step_m"] = round(float(np.median(every)), 2)
    out = [{**point, "elev": float(value)} for point, value in zip(dem_points, conditioned)]
    if len(added_xy):
        lonlat = shapely.get_coordinates(_geometry_to_lonlat(shapely.multipoints(added_xy), origin))
        out.extend({"lon": float(lon), "lat": float(lat), "elev": float(z), "added": True}
                   for (lon, lat), z in zip(lonlat, added_z))
    return out, report
