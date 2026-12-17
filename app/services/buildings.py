"""Building planning shared by the preview and the export mesher.

A *complex* is one Simple 3D Buildings building: an outline with the parts
inside it (or sharing its ``type=building`` relation), plus loose parts and
outlines whose areas overlap it. Each complex stands on one or more *pads*:
flat ground at a datum, which the terrain is levelled to.

The elevation data is partly a surface model, so the ground is first rebuilt
under building footprints from the samples around them (``rebuild_ground``)
and the pads are planned on that rebuilt ground.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .geo import EARTH_RADIUS_M, BBoxMetrics
from .height import estimate_min_height
from .measurements import parse_osm_length
from .scene import Scene, SceneFeature, is_building, is_building_part, is_pin_landmark
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

BUILDING_TYPES = {"Building", "BuildingPart"}

# A part belongs to the outline holding at least this share of its area.
_PART_IN_OUTLINE_SHARE = 0.5
# Relative area below which two footprints only touch.
_OVERLAP_TOLERANCE = 1e-9


@dataclass
class Complex:
    members: list[int]
    outlines: list[int]
    parts: list[int]
    footprint: Any  # lon/lat Shapely geometry, union of every member


@dataclass
class Pad:
    complex_index: int
    members: list[int]
    footprint: Any  # lon/lat
    datum_m: float = 0.0
    relief_m: float = 0.0


@dataclass
class BuildingPlan:
    complexes: list[Complex] = field(default_factory=list)
    pads: list[Pad] = field(default_factory=list)
    pad_of_member: dict[int, int] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)


def _origin(bbox: BBoxMetrics) -> tuple[float, float]:
    return ((bbox.west + bbox.east) / 2.0, (bbox.south + bbox.north) / 2.0)


def _factors(origin):
    import numpy as np

    return np.array([
        math.radians(1.0) * EARTH_RADIUS_M * math.cos(math.radians(origin[1])),
        math.radians(1.0) * EARTH_RADIUS_M,
    ])


def to_metric(geometry, origin):
    """Lon/lat Shapely geometry to local metres (same as ``lonlat_to_m``)."""
    import numpy as np
    import shapely

    factors, offset = _factors(origin), np.array(origin, dtype=float)
    return shapely.transform(geometry, lambda c: (c - offset) * factors)


def from_metric(geometry, origin):
    """Inverse of ``to_metric``."""
    import numpy as np
    import shapely

    factors, offset = _factors(origin), np.array(origin, dtype=float)
    return shapely.transform(geometry, lambda c: c / factors + offset)


def points_to_metric(dem_points, origin):
    import numpy as np

    lonlat = np.array([[p["lon"], p["lat"]] for p in dem_points], dtype=float)
    return (lonlat - np.array(origin)) * _factors(origin)


def is_underground(tags) -> bool:
    """Mapped wholly below ground: ``location=underground`` (or underwater),
    or a negative ``layer`` with no height above ground."""
    if str(tags.get("location", "")).strip().lower() in ("underground", "underwater"):
        return True
    try:
        layer = int(str(tags.get("layer", "0")).strip())
    except ValueError:
        layer = 0
    above = any(tags.get(key) for key in ("height", "building:levels", "building:height"))
    return layer < 0 and not above


def _polygon_entries(features) -> dict[int, tuple[SceneFeature, Any]]:
    from shapely.geometry import shape

    entries = {}
    for index, feature in enumerate(features):
        if feature.rule.scene_type not in BUILDING_TYPES or is_underground(feature.tags):
            continue
        try:
            geometry = shape(feature.geometry)
        except Exception as exc:
            record("buildings", exc, feature)
            continue
        if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if not geometry.is_valid:
            geometry = geometry.buffer(0)
            if geometry.is_empty:
                continue
        entries[index] = (feature, geometry)
    return entries


class _UnionFind:
    def __init__(self, items: Iterable[int]):
        self.root = {item: item for item in items}

    def find(self, item: int) -> int:
        while self.root[item] != item:
            self.root[item] = self.root[self.root[item]]
            item = self.root[item]
        return item

    def union(self, first: int, second: int) -> None:
        a, b = self.find(first), self.find(second)
        if a != b:
            self.root[max(a, b)] = min(a, b)


def _overlaps(first, second) -> bool:
    if not first.intersects(second):
        return False
    tolerance = min(max(first.area, 1e-18), max(second.area, 1e-18)) * _OVERLAP_TOLERANCE
    return first.intersection(second).area > tolerance


def building_complexes(
    features, thin_width_m: float = 0.0,
) -> tuple[list[Complex], dict[int, tuple[SceneFeature, Any]]]:
    """Group buildings and building parts into complexes.

    A member thinner than ``thin_width_m`` (real metres) also joins whatever
    lies within that distance, since thickening it to the width will make
    them touch. Returns the complexes and the polygon entries (``index ->
    (feature, lon/lat geometry)``) they refer to.
    """
    from shapely import STRtree
    from shapely.ops import unary_union

    entries = _polygon_entries(features)
    if not entries:
        return [], entries
    indices = list(entries)
    geometries = [entries[index][1] for index in indices]
    outlines = {
        index for index in indices
        if is_building(entries[index][0].tags)
        and not is_building_part(entries[index][0].tags)
    }
    parts = {index for index in indices if is_building_part(entries[index][0].tags)}
    tree = STRtree(geometries)
    sets = _UnionFind(indices)

    relations: dict[int, set[int]] = {}  # outlines per relation
    relation_members: dict[int, set[int]] = {}
    for index in indices:
        for relation in entries[index][0].building_relation_ids:
            relation_members.setdefault(relation, set()).add(index)
            if index in outlines:
                relations.setdefault(relation, set()).add(index)

    assigned: set[int] = set()
    for index in parts:
        feature, geometry = entries[index]
        candidates = []
        for relation in feature.building_relation_ids:
            for outline in relations.get(relation, ()):
                candidates.append((1, entries[outline][1].intersection(geometry).area, outline))
        for position in tree.query(geometry):
            other = indices[int(position)]
            if other not in outlines:
                continue
            overlap = entries[other][1].intersection(geometry).area
            if overlap >= _PART_IN_OUTLINE_SHARE * max(geometry.area, 1e-18):
                candidates.append((0, overlap, other))
        if candidates:
            sets.union(index, max(candidates)[2])
            assigned.add(index)

    # Shared relations name one building even when members do not overlap.
    for members in relation_members.values():
        first = min(members)
        for other in members:
            sets.union(first, other)

    # Anything else joins what its area overlaps: loose parts, nested or
    # overlapping outlines. Edge contact alone keeps buildings separate.
    for offset, index in enumerate(indices):
        geometry = geometries[offset]
        for position in tree.query(geometry):
            other = indices[int(position)]
            if other <= index:
                continue
            if index in assigned and other in assigned:
                continue
            if _overlaps(geometry, entries[other][1]):
                sets.union(index, other)

    if thin_width_m > 0:
        bounds = unary_union(geometries).bounds
        origin = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
        metric = [to_metric(geometry, origin) for geometry in geometries]
        metric_tree = STRtree(metric)
        for offset, geometry in enumerate(metric):
            if not geometry.buffer(-thin_width_m / 2.0, join_style="mitre").is_empty:
                continue
            for position in metric_tree.query(geometry, predicate="dwithin", distance=thin_width_m):
                sets.union(indices[offset], indices[int(position)])

    grouped: dict[int, list[int]] = {}
    for index in indices:
        grouped.setdefault(sets.find(index), []).append(index)
    complexes = []
    for members in grouped.values():
        members.sort()
        complexes.append(Complex(
            members=members,
            outlines=[index for index in members if index in outlines],
            parts=[index for index in members if index in parts],
            footprint=unary_union([entries[index][1] for index in members]),
        ))
    complexes.sort(key=lambda item: item.members[0])
    return complexes, entries


# ---------------------------------------------------------------------------
# Ground under buildings


def _delaunay_edges(xy):
    import numpy as np
    from scipy.spatial import Delaunay

    simplices = Delaunay(xy).simplices
    edges = np.vstack((simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]))
    edges.sort(axis=1)
    return np.unique(edges, axis=0)


def harmonic_fill(xy, z, unknown):
    """Replace ``z[unknown]`` by the harmonic interpolation of the rest.

    Solves the graph Laplace equation on the Delaunay graph of the samples,
    so it works on rotated or irregular grids. Unknown samples with no path
    to a known one keep their value.
    """
    import numpy as np
    import scipy.sparse as sparse
    import scipy.sparse.linalg as linalg

    z = np.asarray(z, dtype=float).copy()
    unknown = np.asarray(unknown, dtype=bool)
    if not unknown.any() or unknown.all() or len(z) < 3:
        return z
    edges = _delaunay_edges(xy)
    edges = np.vstack((edges, edges[:, ::-1]))
    source, target = edges[:, 0], edges[:, 1]
    keep = unknown[source]
    source, target = source[keep], target[keep]
    position = -np.ones(len(z), dtype=int)
    position[unknown] = np.arange(int(unknown.sum()))
    rows = position[source]
    count = int(unknown.sum())
    degree = np.bincount(rows, minlength=count).astype(float)
    known_target = ~unknown[target]
    rhs = np.bincount(rows[known_target], weights=z[target[known_target]], minlength=count)
    inner = ~known_target
    matrix = sparse.csr_matrix(
        (
            np.concatenate((degree, -np.ones(int(inner.sum())))),
            (
                np.concatenate((np.arange(count), rows[inner])),
                np.concatenate((np.arange(count), position[target[inner]])),
            ),
        ),
        shape=(count, count),
    )
    # Components without a known neighbour are singular; pin them in place.
    from scipy.sparse.csgraph import connected_components

    graph = sparse.csr_matrix(
        (np.ones(int(inner.sum())), (rows[inner], position[target[inner]])),
        shape=(count, count),
    )
    _n, labels = connected_components(graph, directed=False)
    known_neighbours = np.bincount(rows[known_target], minlength=count)
    anchored = np.bincount(labels, weights=known_neighbours) > 0
    loose = ~anchored[labels]
    if loose.any():
        matrix = matrix.tolil()
        for row in np.flatnonzero(loose):
            matrix.rows[row] = [row]
            matrix.data[row] = [1.0]
        matrix = matrix.tocsr()
        rhs = rhs.copy()
        rhs[loose] = z[unknown][loose]
    z[unknown] = linalg.spsolve(matrix.tocsc(), rhs)
    return z


def rebuild_ground(xy, z, footprint_m, margin_m: float):
    """Bare-ground estimate under building footprints (metric inputs).

    Returns ``(z, report)``. The result never rises above the input, since a
    surface model only adds height.
    """
    import numpy as np
    import shapely

    z = np.asarray(z, dtype=float)
    if footprint_m is None or footprint_m.is_empty or len(z) < 3:
        return z, {"rebuilt_samples": 0}
    mask = shapely.dwithin(footprint_m, shapely.points(xy), float(margin_m))
    if not mask.any() or mask.all():
        return z, {"rebuilt_samples": 0}
    rebuilt = np.minimum(harmonic_fill(xy, z, mask), z)
    lowered = z - rebuilt
    return rebuilt, {
        "rebuilt_samples": int(mask.sum()),
        "max_lowered_m": round(float(lowered.max()), 3),
        "mean_lowered_m": round(float(lowered[mask].mean()), 3),
    }


def _perimeter_points(geometry_m, spacing_m: float):
    import numpy as np
    import shapely

    rings = []
    for polygon in getattr(geometry_m, "geoms", [geometry_m]):
        if polygon.geom_type != "Polygon":
            continue
        rings.append(polygon.exterior)
    points = []
    for ring in rings:
        count = max(4, int(math.ceil(ring.length / max(spacing_m, 0.1))))
        distances = np.linspace(0.0, ring.length, count, endpoint=False)
        points.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, distances)))
    return np.vstack(points) if points else np.zeros((0, 2))


class _Ground:
    """Piecewise-linear ground over the DEM samples (metric)."""

    def __init__(self, xy, z):
        import numpy as np
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        self.xy, self.z = xy, np.asarray(z, dtype=float)
        self._linear = LinearNDInterpolator(xy, self.z)
        self._nearest = NearestNDInterpolator(xy, self.z)

    def __call__(self, points):
        import numpy as np

        points = np.asarray(points, dtype=float).reshape(-1, 2)
        values = self._linear(points)
        missing = np.isnan(values)
        if missing.any():
            values[missing] = self._nearest(points[missing])
        return values

    def under(self, geometry_m, spacing_m: float):
        """Ground values on the outline of ``geometry_m`` and inside it."""
        import numpy as np
        import shapely

        perimeter = self(_perimeter_points(geometry_m, spacing_m))
        inside = self.z[shapely.contains_xy(geometry_m, self.xy[:, 0], self.xy[:, 1])]
        return perimeter, np.concatenate((perimeter, inside))


def _ground_clusters(members, entries, min_heights):
    """Split a complex's ground-contact members into overlapping clusters.

    Returns ``(clusters, elevated)`` where each cluster is ``(members,
    ground geometry)``. An outline replaced by its ground parts contributes
    only its uncovered remainder.
    """
    from shapely.ops import unary_union

    ground = [index for index in members if min_heights[index] <= 0.0]
    elevated = [index for index in members if min_heights[index] > 0.0]
    ground_parts = [
        entries[index][1] for index in ground
        if is_building_part(entries[index][0].tags)
    ]
    parts_union = unary_union(ground_parts) if ground_parts else None
    geometry = {}
    for index in ground:
        shape_ = entries[index][1]
        if parts_union is not None and not is_building_part(entries[index][0].tags):
            shape_ = shape_.difference(parts_union)
        if not shape_.is_empty and shape_.area > entries[index][1].area * 1e-6:
            geometry[index] = shape_
    sets = _UnionFind(geometry)
    keys = list(geometry)
    for offset, first in enumerate(keys):
        for second in keys[offset + 1:]:
            if _overlaps(geometry[first], geometry[second]):
                sets.union(first, second)
    clusters: dict[int, list[int]] = {}
    for index in keys:
        clusters.setdefault(sets.find(index), []).append(index)
    return [
        (cluster, unary_union([geometry[index] for index in cluster]))
        for cluster in clusters.values()
    ], elevated + [index for index in ground if index not in geometry]


def plan_buildings(
    bbox: BBoxMetrics,
    dem_points,
    features,
    render_defaults: MeshSettings | None = None,
) -> BuildingPlan:
    """Group buildings into complexes and plan their pads on ``dem_points``.

    ``dem_points`` should already be the rebuilt ground. A single building
    (one outline) and any complex whose ground relief stays within
    ``building_pad_max_relief_m`` (real metres) get one pad. Otherwise each
    cluster of overlapping ground-level members gets its own and the
    elevated members join the pad they overlap most.
    """
    import numpy as np

    defaults = render_defaults or NEUTRAL_SETTINGS
    complexes, entries = building_complexes(features, printable_width_m(defaults))
    underground = sum(
        1 for feature in features
        if feature.rule.scene_type in BUILDING_TYPES and is_underground(feature.tags)
    )
    plan = BuildingPlan(complexes=complexes)
    if not complexes:
        plan.stats = {"underground_buildings": underground, "complexes": 0, "pads": 0}
        return plan
    origin = _origin(bbox)
    if len(dem_points or []) >= 3:
        ground = _Ground(points_to_metric(dem_points, origin), [p["elev"] for p in dem_points])
    else:
        flat = float(dem_points[0]["elev"]) if dem_points else 0.0
        ground = None
    spacing = max(1.0, float(bbox.dem_res_m) / 2.0)
    exaggeration = max(float(defaults.vertical_exaggeration), 1e-9)
    max_relief = float(defaults.building_pad_max_relief_m) * exaggeration
    min_heights = {
        index: estimate_min_height(entry[0].tags, defaults)[0]
        for index, entry in entries.items()
    }
    stepped = 0

    def ground_under(footprint):
        if ground is None:
            return np.array([flat]), np.array([flat])
        return ground.under(to_metric(footprint, origin), spacing)

    def add_pad(complex_index, members, footprint):
        perimeter, values = ground_under(footprint)
        pad = Pad(
            complex_index=complex_index,
            members=sorted(members),
            footprint=footprint,
            datum_m=float(np.median(perimeter)) if len(perimeter) else float(values.mean()),
            relief_m=float(values.max() - values.min()) if len(values) else 0.0,
        )
        plan.pads.append(pad)
        for index in members:
            plan.pad_of_member[index] = len(plan.pads) - 1
        return pad

    for complex_index, complex_ in enumerate(complexes):
        _perimeter, values = ground_under(complex_.footprint)
        relief = float(values.max() - values.min()) if len(values) else 0.0
        clusters, others = _ground_clusters(complex_.members, entries, min_heights)
        # One mapped building has one ground floor however steep its site;
        # only a cluster of several buildings steps with the terrain.
        if relief <= max_relief or len(clusters) <= 1 or len(complex_.outlines) == 1:
            add_pad(complex_index, complex_.members, complex_.footprint)
            continue
        stepped += 1
        first_pad = len(plan.pads)
        for members, footprint in clusters:
            add_pad(complex_index, members, footprint)
        for index in others:
            geometry = entries[index][1]
            overlaps = [
                (geometry.intersection(plan.pads[pad].footprint).area, -pad)
                for pad in range(first_pad, len(plan.pads))
            ]
            best = -max(overlaps)[1]
            plan.pads[best].members.append(index)
            plan.pads[best].members.sort()
            plan.pad_of_member[index] = best

    plan.stats = {
        "underground_buildings": underground,
        "complexes": len(complexes),
        "multipart_complexes": sum(1 for item in complexes if len(item.members) > 1),
        "pads": len(plan.pads),
        "stepped_complexes": stepped,
        "max_pad_relief_m": round(max((pad.relief_m for pad in plan.pads), default=0.0), 3),
    }
    return plan


def level_pads(bbox: BBoxMetrics, dem_points, pads: list[Pad], blend_m: float, barriers=None):
    """Set the samples under each pad to its datum and blend the surroundings.

    Samples inside a footprint take that pad's datum; samples within half a
    DEM cell of one (so the triangles crossing the outline stay level) take
    the lowest datum around; the rest within ``blend_m`` ease toward the
    nearest pad's datum. Samples whose way to the pad crosses ``barriers``
    (metric step breaklines) are left alone: a wall keeps its foot.
    """
    import numpy as np
    import shapely
    from shapely import STRtree

    if not pads or not dem_points:
        return dem_points, {"levelled_samples": 0, "blended_samples": 0, "held_by_breaklines": 0}
    origin = _origin(bbox)
    xy = points_to_metric(dem_points, origin)
    z = np.array([float(p["elev"]) for p in dem_points])
    geometries = [to_metric(pad.footprint, origin) for pad in pads]
    datums = np.array([pad.datum_m for pad in pads])
    tree = STRtree(geometries)
    points = shapely.points(xy)
    rim = float(bbox.dem_res_m) * 0.5
    blend = max(float(blend_m), 0.0)
    target = np.full(len(z), np.nan)
    weight = np.zeros(len(z))

    inside_points, inside_pads = tree.query(points, predicate="within")
    target[inside_points] = datums[inside_pads]
    weight[inside_points] = 1.0
    near_points, near_pads = tree.query(points, predicate="dwithin", distance=rim)
    free = np.isnan(target[near_points])

    def across(rows, pad_rows):
        """Which samples reach their pad only across a barrier."""
        if barriers is None or not len(rows):
            return np.zeros(len(rows), dtype=bool)
        paths = shapely.shortest_line(np.asarray(geometries, dtype=object)[pad_rows], points[rows])
        return shapely.intersects(paths, barriers)

    blocked = across(near_points[free], near_pads[free])
    held = int(blocked.sum())
    free[np.flatnonzero(free)[blocked]] = False
    for point, pad in zip(near_points[free], near_pads[free]):
        value = datums[pad]
        target[point] = value if np.isnan(target[point]) else min(target[point], value)
        weight[point] = 1.0
    levelled = int((weight == 1.0).sum())
    blended = 0
    if blend > 0:
        rest = np.flatnonzero(np.isnan(target))
        if len(rest):
            (found, pad_index), distance = tree.query_nearest(
                points[rest], max_distance=rim + blend, return_distance=True,
            )
            rows = rest[found]
            fraction = np.clip((distance - rim) / blend, 0.0, 1.0)
            ease = 1.0 - fraction * fraction * (3.0 - 2.0 * fraction)
            # query_nearest may return ties; keep the first per sample.
            _unique, first = np.unique(rows, return_index=True)
            rows, pad_index, ease = rows[first], pad_index[first], ease[first]
            blocked = across(rows, pad_index)
            held += int(blocked.sum())
            rows, pad_index, ease = rows[~blocked], pad_index[~blocked], ease[~blocked]
            target[rows] = datums[pad_index]
            weight[rows] = ease
            blended = int((ease > 0).sum())
    changed = ~np.isnan(target)
    new_z = z.copy()
    new_z[changed] = z[changed] + (target[changed] - z[changed]) * weight[changed]
    delta = new_z - z
    result = [
        {**point, "elev": float(value)} if changed[index] else point
        for index, (point, value) in enumerate(zip(dem_points, new_z))
    ]
    return result, {
        "levelled_samples": levelled,
        "blended_samples": blended,
        "held_by_breaklines": held,
        "max_cut_m": round(float(max(0.0, -delta.min())), 3),
        "max_fill_m": round(float(max(0.0, delta.max())), 3),
    }


# Real metres the final ground around a pad may stand above its datum before
# the pad counts as sunk (see ``pads_below_ground``).
PAD_SUNK_TOLERANCE_M = 1.0


def pads_below_ground(bbox: BBoxMetrics, dem_points, pads: list[Pad],
                      tolerance_m: float = PAD_SUNK_TOLERANCE_M) -> dict:
    """Pads whose datum lies more than ``tolerance_m`` below the ground.

    Ground is measured as the pad's datum was: the median of the ground on
    its outline. A conditioning step that moves the ground after the pads
    were planned (sea, lake or river levelling) would bury or float the
    buildings on them; this reports it.
    """
    import numpy as np

    report = {"pads": 0, "max_m": 0.0}
    if not pads or len(dem_points or []) < 3:
        return report
    origin = _origin(bbox)
    ground = _Ground(points_to_metric(dem_points, origin), [p["elev"] for p in dem_points])
    spacing = max(1.0, float(bbox.dem_res_m) / 2.0)
    for pad in pads:
        perimeter, values = ground.under(to_metric(pad.footprint, origin), spacing)
        level = float(np.median(perimeter)) if len(perimeter) else float(values.mean())
        depth = level - pad.datum_m
        if depth > tolerance_m:
            report["pads"] += 1
            report["max_m"] = max(report["max_m"], round(depth, 3))
    return report


def condition_dem_to_buildings(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    scene: Scene,
    render_defaults: MeshSettings | None = None,
    *,
    include_buildings: bool = True,
) -> tuple[list[dict[str, float]], dict, BuildingPlan | None]:
    """Rebuild the ground under buildings, sharpen it at mapped breaklines,
    and level it onto the buildings' pads.

    The breaklines come after the rebuild: the DEM is a surface model, and
    read before it they would carry rooftops into the streets beside a wall.
    Returns ``(dem_points, stats, plan)``. The plan's pad datums refer to
    the returned DEM. The preview and the export mesher share this.
    """
    from shapely.ops import unary_union

    from .breaklines import condition_dem_to_breaklines, step_lines_m

    defaults = render_defaults or NEUTRAL_SETTINGS
    stats: dict = {}
    if not dem_points:
        return dem_points, stats, None
    elevations = [float(p["elev"]) for p in dem_points]
    if max(elevations) - min(elevations) <= 1e-9:
        stats["flat_terrain"] = True
        rebuild = False
    else:
        rebuild = bool(defaults.building_rebuild_ground)
    origin = _origin(bbox)
    if rebuild:
        footprints = [geometry for _feature, geometry in _polygon_entries(scene.features).values()]
        if footprints:
            xy = points_to_metric(dem_points, origin)
            z, stats["ground_rebuild"] = rebuild_ground(
                xy, elevations, to_metric(unary_union(footprints), origin),
                float(defaults.building_ground_margin_m),
            )
            dem_points = [
                {**point, "elev": float(value)}
                for point, value in zip(dem_points, z)
            ]
    dem_points, stats["breaklines"] = condition_dem_to_breaklines(bbox, dem_points, scene, defaults)
    if not include_buildings:
        return dem_points, stats, None
    renderable = tuple(feature for feature in scene.features if feature.is_renderable)
    plan = plan_buildings(bbox, dem_points, renderable, defaults)
    stats["building_pads"] = dict(plan.stats)
    if plan.pads and bool(defaults.building_level_ground) and not stats.get("flat_terrain"):
        dem_points, stats["building_pads"]["levelling"] = level_pads(
            bbox, dem_points, plan.pads,
            float(defaults.building_pad_blend_m),
            barriers=step_lines_m(scene, defaults, origin),
        )
    return dem_points, stats, plan


# ---------------------------------------------------------------------------
# Volumes

# Outline share covered by its parts above which the outline is not drawn
# (Simple 3D Buildings: an outline with parts is a 2D footprint only).
_OUTLINE_REPLACED_SHARE = 0.75
# Real metres a building's foundation reaches below the lowest ground under
# it, so building and terrain always overlap in volume rather than touching.
FOUNDATION_EMBED_M = 0.1
_MIN_PIECE_AREA_M2 = 0.01


def _polygons(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [
        polygon for item in getattr(geometry, "geoms", [])
        for polygon in _polygons(item)
    ]


def _prism(polygon, origin, bottom_z: float, top_z: float):
    """Closed vertical prism over a lon/lat polygon (metres, unscaled).

    The top is a constrained Delaunay triangulation using only the
    polygon's own vertices, so it has no T-junctions to leak through.
    """
    mesh = _flat_prism(to_metric(polygon, origin), bottom_z, top_z)
    if mesh is not None and not (mesh.is_watertight and mesh.is_volume):
        # A footprint pinched to one vertex closes into a non-manifold
        # edge: shrink it imperceptibly so it splits there, and close each
        # lobe on its own.
        import trimesh

        shrunk = to_metric(polygon, origin).buffer(-1e-5, join_style="mitre")
        lobes = [_flat_prism(lobe, bottom_z, top_z) for lobe in _polygons(shrunk)]
        lobes = [lobe for lobe in lobes if lobe is not None]
        mesh = trimesh.util.concatenate(lobes) if lobes else None
    return mesh


def _flat_prism(polygon_m, bottom_z: float, top_z: float):
    import numpy as np

    from .roofs import _triangles

    triangles = _triangles(polygon_m)
    if not len(triangles):
        return None
    points = triangles.reshape(-1, 2)
    _keys, first, inverse = np.unique(np.round(points, 7), axis=0,
                                      return_index=True, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                  & (faces[:, 0] != faces[:, 2])]
    if not len(faces):
        return None
    vertices = np.column_stack([points[first], np.full(len(first), float(top_z))])
    mesh = _close_down(vertices, faces, bottom_z)
    _face_outward(mesh)
    return mesh


def _close_down(vertices, faces, bottom_z: float):
    """Close a triangulated top surface down to a flat bottom, outward wound.

    Top faces are turned to face up, the bottom repeats them reversed, and
    each side quad follows its boundary edge in the top's (counter-
    clockwise) direction, so the shell is consistent by construction.
    """
    import numpy as np
    import trimesh

    top = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    cross = np.cross(top[faces[:, 1]] - top[faces[:, 0]], top[faces[:, 2]] - top[faces[:, 0]])[:, 2]
    faces = np.where((cross < 0)[:, None], faces[:, [0, 2, 1]], faces)
    count = len(top)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    forward = edges[:, 0] * count + edges[:, 1]
    backward = edges[:, 1] * count + edges[:, 0]
    boundary = edges[~np.isin(forward, backward)]
    u, v = boundary[:, 0], boundary[:, 1]
    sides = np.concatenate([np.stack([u, u + count, v + count], axis=1),
                            np.stack([u, v + count, v], axis=1)])
    bottom = top.copy()
    bottom[:, 2] = bottom_z
    return trimesh.Trimesh(
        vertices=np.vstack([top, bottom]),
        faces=np.concatenate([faces, faces[:, ::-1] + count, sides]),
        process=False,
    )


def _face_outward(mesh) -> None:
    """The closed surfaces here are built with one consistent winding (top
    up, bottom down, sides from the top's boundary), so a negative volume
    means all of it is inside out: flip it rather than re-derive every
    face's winding, which dominates the time on thousands of pieces."""
    if mesh.is_winding_consistent:
        if mesh.volume < 0:
            mesh.invert()
    else:
        mesh.fix_normals()


_MITRE = {"join_style": "mitre", "mitre_limit": 2.0}
# Real metres: the slab drawn for building=roof (at least the printable
# width), and the smallest post side.
_CANOPY_THICKNESS_M = 1.0
_MIN_POST_M = 0.3


def _posts(geometry_m, size_m: float, spacing_m: float):
    """Square posts holding up a metric footprint: at its corners and along
    its edges at most ``spacing_m`` apart, inset so they stay under it."""
    from shapely.geometry import box

    posts = []
    for polygon in _polygons(geometry_m):
        inner = polygon.buffer(-size_m / 2.0, **_MITRE)
        if inner.is_empty:
            # Narrower than a post: one post at its middle.
            centre = polygon.representative_point()
            posts.append(box(centre.x - size_m / 2, centre.y - size_m / 2,
                             centre.x + size_m / 2, centre.y + size_m / 2))
            continue
        for part in _polygons(inner):
            ring = part.exterior.simplify(size_m / 2.0)
            coords = list(ring.coords)[:-1]
            points = []
            for (x0, y0), (x1, y1) in zip(coords, coords[1:] + coords[:1]):
                length = math.hypot(x1 - x0, y1 - y0)
                steps = max(1, math.ceil(length / max(spacing_m, size_m)))
                points.extend((x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps)
                              for k in range(steps))
            for x, y in points:
                posts.append(box(x - size_m / 2, y - size_m / 2, x + size_m / 2, y + size_m / 2))
    return posts


def pin_footprint(feature: SceneFeature, defaults: MeshSettings | None):
    """A tower or chimney mapped as a point, as a square footprint: as wide
    as its ``diameter``, at least the printer's minimum wall (real metres).
    Returns the feature with that geometry, or None for any other feature."""
    from shapely.geometry import box, mapping

    geometry = feature.geometry or {}
    if (feature.rule.scene_type not in BUILDING_TYPES or geometry.get("type") != "Point"
            or not is_pin_landmark(feature.tags)):
        return None
    lon, lat = (float(value) for value in geometry["coordinates"][:2])
    diameter = parse_osm_length(feature.tags.get("diameter")) or 0.0
    side = max(float((defaults or NEUTRAL_SETTINGS).minimum_wall_m or 0.0), _MIN_POST_M,
               diameter if diameter <= 100.0 else 0.0)
    half_lat = math.degrees(side / 2.0 / EARTH_RADIUS_M)
    half_lon = half_lat / max(0.01, math.cos(math.radians(lat)))
    square = box(lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)
    return feature.with_geometry(mapping(square))


def printable_width_m(defaults: MeshSettings | None, scale: float | None = None) -> float:
    """Narrowest printable footprint in real metres; 0 when thickening is off."""
    defaults = defaults or NEUTRAL_SETTINGS
    if not defaults.building_thicken_thin_parts:
        return 0.0
    if defaults.minimum_wall_m is not None:
        return float(defaults.minimum_wall_m)
    if scale is not None:
        return float(defaults.minimum_wall_mm or 0.0) / max(scale, 1e-9)
    return 0.0


def generalise_footprint(geometry_m, width_m: float, thicken: bool, report: dict):
    """Make a metric footprint printable at ``width_m``.

    Holes narrower than the width are filled. A polygon wholly thinner than
    it is thickened to it (``thicken``) or dropped; of a wider polygon, the
    appendages thinner than the width are thickened when longer than they
    are wide (``thicken``) and trimmed otherwise. Counts go to ``report``.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from .roofs import _inradius

    if width_m <= 0 or geometry_m.is_empty:
        return geometry_m
    half = width_m / 2.0
    noise = 0.01 * width_m * width_m

    def thickened(polygon):
        return polygon.buffer(max(half - _inradius(polygon), 0.0), **_MITRE)

    kept, changed = [], False
    for polygon in _polygons(geometry_m):
        holes = [ring for ring in polygon.interiors
                 if not Polygon(ring).buffer(-half, **_MITRE).is_empty]
        if len(holes) < len(polygon.interiors):
            report["holes_filled"] += len(polygon.interiors) - len(holes)
            polygon = Polygon(polygon.exterior, holes)
        core = polygon.buffer(-half, **_MITRE).buffer(half, **_MITRE).intersection(polygon)
        if core.is_empty or core.area < noise:
            changed = True
            if thicken:
                report["thickened"] += 1
                kept.append(thickened(polygon))
            else:
                report["dropped_thin"] += 1
            continue
        pieces = [core]
        for rest in _polygons(polygon.difference(core)):
            if rest.area < noise:
                continue
            changed = True
            if thicken and rest.area >= width_m * width_m:
                report["appendages_thickened"] += 1
                pieces.append(thickened(rest))
            else:
                report["trimmed"] += 1
        kept.append(unary_union(pieces) if len(pieces) > 1 else core)
    if not changed:
        return unary_union(kept) if len(kept) > 1 else (kept[0] if kept else Polygon())
    return unary_union(kept) if kept else Polygon()


_TOUCH_M = 0.01  # contact tolerance between members, real metres


def _floating_members(complex_, entries, plan, defaults, parts_union, origin, min_elev) -> set[int]:
    """Members of a complex touching neither the ground nor another member.

    A member touches another when their footprints meet (within
    ``_TOUCH_M``) and their height ranges overlap or abut; it touches the
    ground when it starts at it. Outlines replaced by their parts do not
    count, as they are not drawn.
    """
    from shapely import STRtree

    from .height import estimate_height

    spans, shapes = {}, {}
    for index in complex_.members:
        feature, geometry = entries[index]
        if index in complex_.outlines and parts_union is not None:
            covered = geometry.intersection(parts_union).area / max(geometry.area, 1e-18)
            if covered >= _OUTLINE_REPLACED_SHARE:
                continue
        height = estimate_height(feature.tags, defaults)[0]
        min_height = estimate_min_height(feature.tags, defaults)[0]
        if height <= min_height:
            continue
        pad_index = plan.pad_of_member.get(index)
        floor = plan.pads[pad_index].datum_m - min_elev if pad_index is not None else 0.0
        spans[index] = (floor + min_height, floor + height, min_height <= 0.0)
        shapes[index] = to_metric(geometry, origin)
    order = list(shapes)
    tree = STRtree([shapes[index] for index in order]) if order else None
    floating = set()
    for index in complex_.members:
        if index not in spans:
            continue
        bottom, top, grounded = spans[index]
        if grounded:
            continue
        near = tree.query(shapes[index], predicate="dwithin", distance=_TOUCH_M)
        if not any(
            order[k] != index
            and spans[order[k]][0] <= top + _TOUCH_M and bottom <= spans[order[k]][1] + _TOUCH_M
            for k in near
        ):
            floating.add(index)
    return floating


def _is_canopy(tags) -> bool:
    """building=roof standing on nothing mapped (no min_height or min_level)."""
    return (str(tags.get("building", "")).lower() == "roof"
            and estimate_min_height(tags, None)[1] == "ground")


def _attached_canopies(entries, plan, defaults, origin, min_elev, canopy_m) -> set[int]:
    """Canopies held by something standing on the ground.

    A canopy is the slab ``canopy_m`` thick under its top. It is held when
    its footprint meets (within ``_TOUCH_M``) another drawn building or part
    whose height range reaches the slab, or a canopy held that way (a fuel
    station roof built against its shop). The rest float: they get posts.
    """
    from shapely import STRtree

    from .height import estimate_height

    canopies = {index for index, (feature, _geometry) in entries.items() if _is_canopy(feature.tags)}
    if not canopies:
        return set()
    order = list(entries)
    shapes, spans = [], []
    for index in order:
        feature, geometry = entries[index]
        height = estimate_height(feature.tags, defaults)[0]
        bottom = estimate_min_height(feature.tags, defaults)[0]
        if index in canopies:
            bottom = max(0.0, height - canopy_m)
        pad_index = plan.pad_of_member.get(index)
        floor = plan.pads[pad_index].datum_m - min_elev if pad_index is not None else 0.0
        shapes.append(to_metric(geometry, origin))
        spans.append((floor + bottom, floor + height))
    tree = STRtree(shapes)
    held = {k for k, index in enumerate(order) if index not in canopies}
    queue = list(held)
    while queue:
        k = queue.pop()
        bottom, top = spans[k]
        for j in tree.query(shapes[k], predicate="dwithin", distance=_TOUCH_M):
            j = int(j)
            if j in held or order[j] not in canopies:
                continue
            if spans[j][0] <= top + _TOUCH_M and bottom <= spans[j][1] + _TOUCH_M:
                held.add(j)
                queue.append(j)
    return {order[k] for k in held if order[k] in canopies}


def _coloured_union(solids):
    """Union for display: ``(mesh, source face index per output face)``.

    Overlapping pieces would z-fight in the viewer, so they are fused like
    the export; manifold's face ids tell each output face's source face.
    Falls back to plain concatenation if the union fails.
    """
    import numpy as np
    import trimesh

    concatenated = trimesh.util.concatenate(solids)
    identity = np.arange(len(concatenated.faces))
    if len(solids) == 1:
        return concatenated, identity
    try:
        import manifold3d

        centre = concatenated.bounds.mean(axis=0)
        inputs, offset = [], 0
        for solid in solids:
            inputs.append(manifold3d.Manifold(manifold3d.Mesh(
                np.asarray(solid.vertices - centre, dtype=np.float32),
                np.asarray(solid.faces, dtype=np.uint32),
                face_id=np.arange(len(solid.faces), dtype=np.uint32) + offset,
            )))
            offset += len(solid.faces)
        result = manifold3d.Manifold.batch_boolean(inputs, manifold3d.OpType.Add).to_mesh()
        vertices = np.asarray(result.vert_properties, dtype=float)[:, :3] + centre
        faces = np.asarray(result.tri_verts, dtype=np.int64)
        source = np.asarray(result.face_id, dtype=np.int64)
        if not len(faces) or len(source) != len(faces) or source.max() >= offset:
            raise ValueError("union lost its faces")
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), source
    except Exception as exc:
        record("buildings", exc, outcome=FALLBACK)
        return concatenated, identity


def _mapped_colour(tags, prefix: str) -> str | None:
    value = str(tags.get(f"{prefix}:colour") or tags.get(f"{prefix}:color") or "").strip()
    return value or None


def viewer_buildings(bbox, dem_points, plan, features, render_defaults=None, scale=1.0) -> dict | None:
    """The export's building geometry for the 3D viewer, as compact arrays.

    Vertices are metres east/north of the bbox centre (``origin``, lon/lat)
    with absolute elevations, so the viewer can place each complex on its
    own terrain: ``complexes`` lists each one's vertex range and pad datum.
    Faces index ``palette``, the mapped colours (None = default).
    """
    import base64

    import numpy as np

    if plan is None:
        return None
    meshes, _jobs, report = building_solids(bbox, dem_points, plan, features, render_defaults,
                                            scale, for_viewer=True)
    min_elev = min(float(p["elev"]) for p in dem_points) if dem_points else 0.0
    palette: list[str | None] = [None]
    palette_index = {None: 0}
    vertices, faces, colours, complexes = [], [], [], []
    offset = 0
    for mesh in meshes:
        v = np.asarray(mesh.vertices, dtype=float).copy()
        v[:, 2] += min_elev
        vertices.append(v)
        faces.append(np.asarray(mesh.faces) + offset)
        for colour in mesh.metadata["face_colours"]:
            if colour not in palette_index:
                palette_index[colour] = len(palette)
                palette.append(colour)
            colours.append(palette_index[colour])
        complexes.append({"vertex_start": offset, "vertex_count": len(v),
                          "datum_m": round(float(mesh.metadata["datum_m"]), 3)})
        offset += len(v)
    if not meshes:
        return {"origin": list(_origin(bbox)), "vertices": "", "faces": "", "face_colours": "",
                "palette": palette, "complexes": [], "report": report}

    def encode(array, dtype):
        return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")

    return {
        "origin": list(_origin(bbox)),
        "vertices": encode(np.concatenate(vertices), "<f4"),
        "faces": encode(np.concatenate(faces), "<u4"),
        "face_colours": encode(np.asarray(colours), "<u2"),
        "palette": palette,
        "complexes": complexes,
        "report": report,
    }


def _roofed_prism(polygon, origin, bottom_z: float, wall_top_z: float, model):
    """Walls to ``wall_top_z`` under ``model``'s roof, as one closed solid.

    Returns None when the roof cannot be closed, so the caller can fall back
    to a flat top.
    """
    import numpy as np

    from .roofs import roof_surface

    surface = roof_surface(model, to_metric(polygon, origin))
    if surface is None:
        return None
    vertices, faces = surface
    vertices = np.asarray(vertices, dtype=float)
    vertices[:, 2] += wall_top_z
    mesh = _close_down(vertices, faces, bottom_z)
    mesh.merge_vertices()
    # A volume that is all roof has its eaves on its bottom: those sides
    # collapse to edges, and the solid stays closed without them.
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-9))
    mesh.remove_unreferenced_vertices()
    _face_outward(mesh)
    if not (mesh.is_watertight and mesh.is_volume):
        return None
    return mesh


# Height sources that give the walls' height, the roof coming on top.
_ROOF_ABOVE_SOURCES = {"building:levels", "default", "typology_default"}


def building_solids(
    bbox: BBoxMetrics,
    dem_points,
    plan: BuildingPlan,
    features,
    render_defaults: MeshSettings | None = None,
    scale: float = 1.0,
    *,
    for_viewer: bool = False,
):
    """Build one solid per building complex on its pads.

    ``features`` is the sequence the plan was made from and ``dem_points``
    the terrain the model is meshed on. Returns ``(meshes, hole_jobs,
    report)`` where ``hole_jobs`` are ``(lon/lat footprint, bottom_z)`` for
    the terrain sockets, ``bottom_z`` relative to the lowest DEM sample like
    every other mesher height.

    ``for_viewer`` skips the boolean merge and the scaling: each complex is
    its pieces concatenated, in metres, with ``metadata["face_colours"]``
    (the mapped ``building:colour`` or ``roof:colour`` per face, or None)
    and ``metadata["datum_m"]`` (its first pad's absolute datum).
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    from .height import _floor_height, estimate_height
    from .parts import PART_COLORS
    from .solids import _merge_building_assembly
    from .roofs import roof_height, roof_model, roof_shape

    defaults = render_defaults or NEUTRAL_SETTINGS
    report = {
        "complexes": len(plan.complexes),
        "pads": len(plan.pads),
        "outlines_replaced_by_parts": 0,
        "outline_remainders": 0,
        "filled_elevated_parts": 0,
        "skipped_empty_interval": 0,
        "skipped_tiny": 0,
        "volumes": 0,
        "foundations": 0,
        "max_foundation_m": 0.0,
        "height_sources": {},
        "roofs": {
            "shapes": {}, "height_sources": {}, "unsupported_shapes": {},
            "above_levels": 0, "flat_fallbacks": 0,
        },
    }
    roofs_report = report["roofs"]
    if not plan.complexes:
        return [], [], report
    origin = _origin(bbox)
    patch = box(bbox.west, bbox.south, bbox.east, bbox.north)
    min_elev = min(float(p["elev"]) for p in dem_points) if dem_points else 0.0
    ground = (
        _Ground(points_to_metric(dem_points, origin), [p["elev"] for p in dem_points])
        if len(dem_points) >= 3 else None
    )
    spacing = max(1.0, float(bbox.dem_res_m) / 2.0)
    # Light structures (raised parts, building=roof): "solid" fills them to
    # the ground; "open" rests them on what is mapped below, with posts where
    # nothing is; "as_mapped" leaves them as tagged, possibly floating.
    light = str(defaults.building_light_structures)
    post_spacing_m = float(defaults.building_post_spacing_m)
    with_roofs = bool(defaults.building_roofs)
    # Ring spacing of curved roofs: model millimetres back to real metres.
    roof_step_m = float(defaults.building_roof_resolution_mm) / max(scale, 1e-9)

    # Narrowest printable footprint, in real metres.
    min_width_m = printable_width_m(defaults, scale)
    thin = report["thin_parts"] = {
        "minimum_width_m": round(min_width_m, 3), "thickened": 0,
        "appendages_thickened": 0, "trimmed": 0, "dropped_thin": 0, "holes_filled": 0,
        "bridged": 0, "anchored": 0, "kept_touching": 0,
    }
    light_report = report["light_structures"] = {
        "mode": light, "canopies": 0, "canopies_attached": 0, "resting_on_parts": 0,
        "on_posts": 0, "posts": 0, "left_open": 0,
    }
    canopy_m = max(_CANOPY_THICKNESS_M, min_width_m)

    def count(bucket: dict, key: str) -> None:
        bucket[key] = bucket.get(key, 0) + 1

    def printable(geometry, thicken: bool):
        """Generalise a lon/lat footprint; returns lon/lat."""
        if min_width_m <= 0 or geometry.is_empty:
            return geometry
        result = generalise_footprint(to_metric(geometry, origin), min_width_m, thicken, thin)
        return from_metric(result, origin)

    entries = _polygon_entries(features)
    color = PART_COLORS["building"]
    meshes, hole_jobs = [], []
    # Canopies that touch something standing on the ground hang from it;
    # the others stand on posts (unless solid fills them).
    attached = (_attached_canopies(entries, plan, defaults, origin, min_elev, canopy_m)
                if light != "solid" else set())

    def metric_area(geometry) -> float:
        return to_metric(geometry, origin).area

    for complex_index, complex_ in enumerate(plan.complexes):
        pads = [
            index for index, pad in enumerate(plan.pads)
            if pad.complex_index == complex_index
        ]
        parts_union = unary_union([entries[index][1] for index in complex_.parts]) if complex_.parts else None
        part_bottoms = {
            index: estimate_min_height(entries[index][0].tags, defaults)[0] for index in complex_.parts
        }

        def under_parts(outline_height: float):
            """What an outline's remainder leaves to the parts: those on the
            ground and, unless solid, raised ones within its height (or it
            would fill a colonnade's bays). Parts above its top, such as
            merlons on its walls, rest on it."""
            cut = [entries[index][1] for index, bottom in part_bottoms.items()
                   if bottom <= 0.0 or (light != "solid" and bottom < outline_height - 1e-9)]
            return unary_union(cut) if cut else None

        # Only floating members are reshaped: one standing on the ground or
        # touching another drawn member keeps its mapped footprint, however
        # thin (merlons on a wall, corbels under a crown, loggia pillars).
        floating = _floating_members(complex_, entries, plan, defaults, parts_union, origin,
                                     min_elev) if min_width_m > 0 else set()
        thin["kept_touching"] += len(complex_.members) - len(floating)
        # Printable footprints: floating thin members thickened, and bridged
        # to the members of their building closer than the printable width.
        shaped = {
            index: printable(entries[index][1], thicken=True) if index in floating
            else entries[index][1]
            for index in complex_.members
        }
        if floating and len(complex_.members) > 1:
            metric = {index: to_metric(geometry, origin) for index, geometry in shaped.items()}
            originals = {index: to_metric(entries[index][1], origin) for index in complex_.members}
            slender = {
                index for index, original in originals.items()
                if index in floating and original.buffer(-min_width_m / 2.0, **_MITRE).is_empty
            }
            from shapely import STRtree

            order = list(complex_.members)
            tree = STRtree([metric[index] for index in order])
            for index in slender:
                grown, bridges = metric[index], []
                near = [order[int(k)] for k in tree.query(grown, predicate="dwithin", distance=min_width_m)]
                for other in near:
                    neighbour = metric[other]
                    if other == index or grown.intersects(neighbour):
                        continue
                    gap = grown.distance(neighbour)
                    if gap >= min_width_m:
                        continue
                    reach = gap / 2.0 + 0.05 * min_width_m
                    bridge = grown.buffer(reach).intersection(neighbour.buffer(reach))
                    if not bridge.is_empty:
                        bridges.append(bridge)
                        thin["bridged"] += 1
                # Touching a wide member (a pilaster on a wall) it is already
                # printable with it: grow only into that member, not outward.
                wide = [metric[other] for other in near
                        if other not in slender and other != index
                        and originals[index].distance(metric[other]) < 0.05 * min_width_m]
                if wide:
                    keep = unary_union([originals[index], *wide, *bridges])
                    grown = grown.intersection(keep)
                    thin["anchored"] += 1
                if bridges or wide:
                    shaped[index] = from_metric(unary_union([grown, *bridges]), origin)

        # What each member draws, in absolute model heights (above min_elev).
        volumes = []  # (index, geometry, bottom, top, floor, wall_top, roof)
        floating_canopies = set()
        for index in complex_.members:
            feature, geometry = entries[index]
            tags = feature.tags
            height, source = estimate_height(tags, defaults)
            min_height, min_source = estimate_min_height(tags, defaults)
            count(report["height_sources"], source)
            canopy = light != "solid" and _is_canopy(tags)
            if height <= min_height:
                report["skipped_empty_interval"] += 1
                continue
            # The printable footprint; then drop what clipping and outline
            # remainders leave thinner than printable.
            geometry = shaped[index]
            full_geometry = geometry
            trimmed = False
            if index in complex_.outlines and parts_union is not None:
                covered = geometry.intersection(parts_union).area / max(geometry.area, 1e-18)
                if covered >= _OUTLINE_REPLACED_SHARE:
                    report["outlines_replaced_by_parts"] += 1
                    continue
                cut = under_parts(height)
                if cut is not None:
                    geometry = geometry.difference(cut)
                    trimmed = True
                report["outline_remainders"] += 1
            if not patch.covers(geometry):
                geometry = geometry.intersection(patch)
                trimmed = True
            if trimmed:
                geometry = printable(geometry, thicken=False)
            if geometry.is_empty or metric_area(geometry) < _MIN_PIECE_AREA_M2:
                report["skipped_tiny"] += 1
                continue
            pad = plan.pads[plan.pad_of_member[index]] if index in plan.pad_of_member else None
            floor = (pad.datum_m if pad is not None else min_elev) - min_elev
            roof = None
            shape, unsupported = roof_shape(tags) if with_roofs else ("flat", None)
            if unsupported:
                count(roofs_report["unsupported_shapes"], unsupported)
            if shape != "flat":
                # building:levels counts the floors below the roof, so the
                # roof sits on top of them; a mapped height includes it. The
                # fallback and by-type heights are walls: a roof carved out of
                # a guess left wide buildings as all roof. A canopy's height
                # is its slab, and a landmark's is its overall height.
                above = source in _ROOF_ABOVE_SOURCES and not canopy
                full_m = to_metric(full_geometry, origin)
                rise, rise_source = roof_height(
                    shape, tags, full_m, math.inf if above else height - min_height,
                    _floor_height(tags, defaults),
                )
                roof = roof_model(shape, tags, full_m, rise, roof_step_m) if rise > 0 else None
                if roof is not None:
                    count(roofs_report["shapes"], shape)
                    count(roofs_report["height_sources"], rise_source)
                    if above:
                        height += rise
                        roofs_report["above_levels"] += 1
            wall_top = floor + height - (roof.height_m if roof is not None else 0.0)
            if canopy:
                # building=roof: a roof on supports, drawn as a slab under it.
                min_height = max(0.0, wall_top - floor - canopy_m)
                light_report["canopies"] += 1
                if index in attached:
                    light_report["canopies_attached"] += 1
                else:
                    floating_canopies.add(index)
            volumes.append((index, geometry, floor + min_height, floor + height, floor, wall_top, roof))

        pieces = []  # (geometry, bottom_z, wall_top_z, roof, owner member)
        standing: dict[int, list] = {}  # pad -> footprints resting on its floor
        for index, geometry, bottom, _top, floor, wall_top, roof in volumes:
            pieces.append((geometry, bottom, wall_top, roof, index))
            pad_index = plan.pad_of_member.get(index)
            if bottom <= floor + 1e-9:
                standing.setdefault(pad_index, []).append(geometry)
            if bottom <= floor + 1e-9 or index in attached:
                continue
            if light == "as_mapped" and index not in floating_canopies:
                continue
            # An elevated part rests on whatever is below it; fill the gap
            # down to the top of its walls. Where nothing is, "solid" fills
            # down to the floor and "open" leaves it open, adding posts only
            # when nothing at all holds the part up.
            import shapely

            shapely.prepare(geometry)
            below = sorted(
                (other for other in volumes
                 if other[0] != index and other[2] < bottom - 1e-9 and geometry.intersects(other[1])),
                key=lambda other: -other[5],
            )
            filled = supported = False
            taken = []  # supports already used, highest first
            for other in below:
                other_geometry, other_wall_top = other[1], other[5]
                # Clip the (often large) part to the support's box first. The
                # clip can return an invalid polygon (a vertex of the part on
                # the box edge, where the cut passes), which breaks the overlay.
                clipped = shapely.clip_by_rect(geometry, *other_geometry.bounds)
                if not clipped.is_valid:
                    clipped = clipped.buffer(0)
                overlap = clipped.intersection(other_geometry)
                higher = [g for g in taken if g.intersects(overlap)]
                if higher and not overlap.is_empty:
                    overlap = overlap.difference(unary_union(higher))
                taken.append(other_geometry)
                if overlap.is_empty or metric_area(overlap) < _MIN_PIECE_AREA_M2:
                    continue
                supported = True
                if other_wall_top < bottom - 1e-9:
                    pieces.append((overlap, other_wall_top, bottom, None, index))
                    filled = True
            remaining = geometry.difference(unary_union(taken)) if taken else geometry
            if not remaining.is_empty and metric_area(remaining) >= _MIN_PIECE_AREA_M2:
                if light == "solid":
                    pieces.append((remaining, floor, bottom, None, index))
                    standing.setdefault(pad_index, []).append(remaining)
                    filled = True
                elif not supported:
                    posts = _posts(to_metric(remaining, origin), max(min_width_m, _MIN_POST_M),
                                   post_spacing_m)
                    for post in posts:
                        post = from_metric(post, origin)
                        pieces.append((post, floor, bottom, None, index))
                        standing.setdefault(pad_index, []).append(post)
                    light_report["on_posts"] += 1
                    light_report["posts"] += len(posts)
                else:
                    light_report["left_open"] += 1
            if light == "open" and supported:
                light_report["resting_on_parts"] += 1
            if filled:
                report["filled_elevated_parts"] += 1

        solids = []
        owners = []  # member whose colours each solid takes, None for foundations
        for geometry, bottom, wall_top, roof, owner in pieces:
            for polygon in _polygons(geometry):
                if metric_area(polygon) < _MIN_PIECE_AREA_M2:
                    continue
                solid = None
                if roof is not None:
                    solid = _roofed_prism(polygon, origin, bottom, wall_top, roof)
                    if solid is None:
                        roofs_report["flat_fallbacks"] += 1
                if solid is None:
                    # Flat at half the roof: the roof's mean height on a gable.
                    top = wall_top + (roof.height_m / 2.0 if roof is not None else 0.0)
                    solid = _prism(polygon, origin, bottom, top) if top > bottom + 1e-6 else None
                if solid is not None:
                    solids.append(solid)
                    owners.append(owner)
        if not solids:
            continue
        report["volumes"] += len(volumes)

        for pad_index in pads:
            pad = plan.pads[pad_index]
            # Thickened parts may reach past the mapped footprint.
            footprint = unary_union([pad.footprint, *standing.get(pad_index, [])]).intersection(patch)
            if footprint.is_empty:
                continue
            datum = pad.datum_m - min_elev
            lowest = datum
            if ground is not None:
                _perimeter, values = ground.under(to_metric(footprint, origin), spacing)
                if len(values):
                    lowest = min(datum, float(values.min()) - min_elev)
            bottom = lowest - FOUNDATION_EMBED_M
            for polygon in _polygons(footprint):
                if metric_area(polygon) < _MIN_PIECE_AREA_M2:
                    continue
                foundation = _prism(polygon, origin, bottom, datum)
                if foundation is not None:
                    solids.append(foundation)
                    owners.append(None)
            report["foundations"] += 1
            report["max_foundation_m"] = max(report["max_foundation_m"], round(datum - lowest, 3))
            hole_jobs.append((footprint, bottom))

        if for_viewer:
            colours = []
            for solid, owner in zip(solids, owners):
                tags = entries[owner][0].tags if owner is not None else {}
                wall, roof_colour = _mapped_colour(tags, "building"), _mapped_colour(tags, "roof")
                # Tops (any upward face) take the roof colour, sides the wall's.
                up = solid.face_normals[:, 2] > 1e-3
                colours.extend(roof_colour or wall if facing else wall for facing in up)
            building, face_source = _coloured_union(solids)
            building.metadata["face_colours"] = [colours[index] for index in face_source]
            building.metadata["datum_m"] = plan.pads[pads[0]].datum_m if pads else min_elev
            building.metadata["building_complex"] = complex_index
            meshes.append(building)
            continue
        for solid in solids:
            solid.visual.face_colors = color
        building = _merge_building_assembly(solids)
        if building is None:
            continue
        building.apply_scale(scale)
        building.metadata["building_complex"] = complex_index
        meshes.append(building)
    return meshes, hole_jobs, report
