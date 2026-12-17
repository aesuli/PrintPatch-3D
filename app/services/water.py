"""Sea and lake geometry, flat water levels, and DEM conditioning to water."""
from __future__ import annotations

import logging
import math

from .geo import BBoxMetrics, _geometry_to_metric, _haversine_m, lonlat_to_m, _origin
from .scene import Scene
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

logger = logging.getLogger(__name__)


def _sea_reference_geometry(bbox: BBoxMetrics, scene: Scene):
    """Return the uncut OSM sea inside the patch, or ``None`` without coast."""
    try:
        from shapely.geometry import box, shape

        coastlines = []
        for feature in scene.features:
            if feature.rule.scene_type != "Coastline":
                continue
            line = shape(feature.geometry)
            if line.geom_type == "LineString":
                coastlines.append(line)
            elif line.geom_type == "MultiLineString":
                coastlines.extend(line.geoms)
        if not coastlines:
            return None
        return _sea_inside_patch(
            box(bbox.west, bbox.south, bbox.east, bbox.north), coastlines
        )
    except Exception as exc:
        record("water", exc, outcome=FALLBACK)
        return None


COASTLINE_GAP_M = 500.0


def _bridge_coastline_gaps(coastlines, patch=None, max_gap_m=COASTLINE_GAP_M):
    """Close small gaps between coastline ways.

    A coastline that stops short of the next way (a missing or broken way
    in OSM) leaves the patch undivided and all of it land. Joined end to
    start, the coast keeps its direction (land left, sea right). Returns
    the coastlines with the bridges added; open ends left inside ``patch``
    are logged.
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import linemerge

    merged = linemerge(coastlines, directed=True)
    chains = [
        chain for chain in getattr(merged, "geoms", [merged])
        if not chain.is_empty and not chain.is_closed
    ]
    if not chains:
        return list(coastlines)
    mean_lat = sum(chain.coords[0][1] for chain in chains) / len(chains)
    lon_m = 111_320.0 * math.cos(math.radians(mean_lat))

    def gap_m(a, b):
        return math.hypot((a[0] - b[0]) * lon_m, (a[1] - b[1]) * 111_320.0)

    candidates = sorted(
        (gap_m(end.coords[-1], start.coords[0]), i, j)
        for i, end in enumerate(chains)
        for j, start in enumerate(chains)
        if gap_m(end.coords[-1], start.coords[0]) <= max_gap_m
    )
    ended, started = set(), set()
    bridges = []
    for gap, i, j in candidates:
        if i in ended or j in started:
            continue
        ended.add(i)
        started.add(j)
        bridges.append(LineString([chains[i].coords[-1], chains[j].coords[0]]))
        if gap > 0:
            logger.info("bridged a %.0f m gap in the coastline", gap)
    if patch is not None:
        open_ends = [
            point for k, chain in enumerate(chains)
            for point, done in ((chain.coords[-1], k in ended),
                                (chain.coords[0], k in started))
            if not done and patch.contains(Point(point))
        ]
        if open_ends:
            logger.warning(
                "the coastline has %d open end(s) inside the patch, more than "
                "%.0f m from the next way; the sea may be missing there: %s",
                len(open_ends), max_gap_m,
                ", ".join(f"{lat:.5f},{lon:.5f}" for lon, lat in open_ends[:5]),
            )
    return [*coastlines, *bridges]


def _sea_inside_patch(patch, coastlines):
    """Classify crop cells using OSM's land-left/sea-right coastline rule."""
    if not coastlines:
        return None
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union

    coastlines = _bridge_coastline_gaps(coastlines, patch)

    # Noding the clipped coastline with the patch boundary divides a
    # coast-crossing crop into closed cells. If the nearest coast is outside
    # the crop, polygonize returns the whole patch as one cell, which can still
    # be classified from the directed line.
    clipped_lines = []
    directed_segments = []
    for coastline in coastlines:
        clipped = coastline.intersection(patch)
        if not clipped.is_empty:
            clipped_lines.append(clipped)
        coordinates = list(coastline.coords)
        directed_segments.extend(
            (LineString([first, second]), first, second)
            for first, second in zip(coordinates, coordinates[1:])
            if first != second
        )
    if not directed_segments:
        return None
    linework = [patch.boundary, *clipped_lines]
    cells = list(polygonize(unary_union(linework)))
    if not cells:
        cells = [patch]

    sea_cells = []
    for cell in cells:
        sample = cell.representative_point()
        _segment, first, second = min(
            directed_segments,
            key=lambda item: item[0].distance(sample),
        )
        # Positive cross product is left of the directed way (land); negative
        # is right (sea), per the OSM coastline direction convention.
        cross = (
            (second[0] - first[0]) * (sample.y - first[1])
            - (second[1] - first[1]) * (sample.x - first[0])
        )
        if cross < 0:
            sea_cells.append(cell.intersection(patch))
    return unary_union(sea_cells) if sea_cells else None


def _sea_datum_m(render_defaults: MeshSettings | None) -> float | None:
    """Return the absolute sea datum once the DEM has been conditioned to it."""
    value = (render_defaults or NEUTRAL_SETTINGS).sea_datum_applied_m
    return None if value is None else float(value)


def _flat_water_components(
    geometry, dem_points, sea_geometry=None, sea_level_m: float | None = None,
):
    """Return `(polygon, absolute_elevation)` pairs for still-water regions.

    Components that include any sea take ``sea_level_m`` instead of a DEM
    statistic, so every piece of the sea (and a lake joined to it) shares one
    datum.
    """
    if geometry is None or geometry.is_empty:
        return []
    from statistics import median

    from shapely.geometry import Polygon

    def polygons(value):
        if isinstance(value, Polygon):
            yield value
            return
        for part in getattr(value, "geoms", ()):
            yield from polygons(part)

    # A spatial index: thousands of lakes over a large grid were a scan of
    # every point per lake (11 minutes on 100 km).
    import numpy as np
    import shapely
    from shapely.strtree import STRtree

    locations = shapely.points([(point["lon"], point["lat"]) for point in dem_points])
    point_elevations = np.asarray([float(point["elev"]) for point in dem_points])
    tree = STRtree(locations)
    resolved = []
    for polygon in polygons(geometry):
        if (
            sea_level_m is not None
            and sea_geometry is not None
            and not sea_geometry.is_empty
            and polygon.intersection(sea_geometry).area > 0
        ):
            resolved.append((polygon, float(sea_level_m)))
            continue
        elevations = point_elevations[tree.query(polygon, predicate="covers")].tolist()
        if not elevations and len(locations):
            # The twelve nearest samples: widen the search until it holds them.
            reach = max(1e-5, *(np.subtract(polygon.bounds[2:], polygon.bounds[:2])))
            while True:
                candidates = np.sort(tree.query(polygon, predicate="dwithin", distance=reach))
                if len(candidates) >= min(12, len(locations)):
                    break
                reach *= 2.0
            order = np.argsort(shapely.distance(polygon, locations[candidates]), kind="stable")
            elevations = point_elevations[candidates[order[:12]]].tolist()
        if elevations:
            resolved.append((polygon, float(median(elevations))))
    return resolved


def _shore_constraint_points(flat_levels, spacing_m: float, recess_m: float):
    """Sample water boundaries at their exact visible elevation."""
    constrained = []
    spacing_m = max(0.5, float(spacing_m))
    for polygon, level in flat_levels:
        rings = [polygon.exterior, *polygon.interiors]
        for ring in rings:
            coordinates = list(ring.coords)
            for first, second in zip(coordinates, coordinates[1:]):
                length = _haversine_m(*first[:2], *second[:2])
                steps = max(1, int(math.ceil(length / spacing_m)))
                for index in range(steps):
                    fraction = index / steps
                    constrained.append({
                        "lon": first[0] + fraction * (second[0] - first[0]),
                        "lat": first[1] + fraction * (second[1] - first[1]),
                        "elev": float(level) - recess_m,
                    })
    return constrained


def _coast_band_m(distance_m: float, dem_res_m: float) -> float:
    """Return a coastal band, at least 1.5 DEM cells wide unless disabled."""
    if distance_m <= 0:
        return 0.0
    return max(float(distance_m), 1.5 * float(dem_res_m))


def _smoothstep(fraction):
    import numpy as np

    clipped = np.clip(fraction, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _condition_coastal_dem(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    sea,
    datum_m: float,
    adjust_distance_m: float,
    blend_distance_m: float = 0.0,
) -> tuple[list[dict[str, float]], dict]:
    """Make the DEM agree with a flat sea at ``datum_m``.

    DEM samples inside the OSM sea are bathymetry or coarse-cell noise, so
    they are set to the datum; the seabed then cannot set the model's Z
    origin or the sea level. Land samples below the datum within the
    adjustment band of the sea are raised to it, so terrain never rises from
    below the sea surface to meet it. Inland land below the datum is real
    relief (polders, depressions) and is left alone.

    Land above the datum within the blend band is eased down towards it with
    a smoothstep of the distance from the sea, so the bank meets the water
    without a vertical step and regains its mapped relief at the band edge.
    """
    report = {
        "sea_datum_m": float(datum_m),
        "adjust_distance_m": 0.0,
        "blend_distance_m": 0.0,
        "sea_samples_set_to_datum": 0,
        "bathymetry_samples_excluded": 0,
        "land_samples_raised": 0,
        "max_land_raise_m": 0.0,
        "bank_samples_blended": 0,
        "max_bank_lowering_m": 0.0,
        "reasons": [],
    }
    if sea is None or sea.is_empty or not dem_points:
        return dem_points, report
    import numpy as np
    import shapely

    origin = _origin(bbox)
    xy = np.asarray([
        lonlat_to_m(point["lon"], point["lat"], origin) for point in dem_points
    ])
    sea_m = _geometry_to_metric(sea, origin)
    locations = shapely.points(xy)
    elevations = np.asarray([float(point["elev"]) for point in dem_points])
    in_sea = shapely.covers(sea_m, locations)

    adjust_band = _coast_band_m(adjust_distance_m, bbox.dem_res_m)
    blend_band = _coast_band_m(blend_distance_m, bbox.dem_res_m)
    reach = max(adjust_band, blend_band)
    distance = np.full(len(dem_points), np.inf)
    if reach > 0:
        candidates = np.flatnonzero(
            ~in_sea & shapely.dwithin(sea_m, locations, reach)
        )
        if candidates.size:
            distance[candidates] = shapely.distance(sea_m, locations[candidates])
    raise_land = ~in_sea & (elevations < datum_m) & (distance <= adjust_band)
    blend_land = (
        ~in_sea & (elevations > datum_m) & (distance < blend_band)
        if blend_band > 0 else np.zeros(len(dem_points), dtype=bool)
    )
    conditioned = elevations.copy()
    conditioned[in_sea] = datum_m
    conditioned[raise_land] = datum_m
    if blend_land.any():
        weight = _smoothstep(distance[blend_land] / blend_band)
        conditioned[blend_land] = (
            datum_m + (elevations[blend_land] - datum_m) * weight
        )
    lowered = elevations - conditioned
    report.update({
        "adjust_distance_m": round(adjust_band, 3),
        "blend_distance_m": round(blend_band, 3),
        "sea_samples_set_to_datum": int((in_sea & (elevations != datum_m)).sum()),
        "bathymetry_samples_excluded": int((in_sea & (elevations < datum_m)).sum()),
        "land_samples_raised": int(raise_land.sum()),
        "max_land_raise_m": (
            round(float((datum_m - elevations[raise_land]).max()), 3)
            if raise_land.any() else 0.0
        ),
        "bank_samples_blended": int((blend_land & (lowered > 1e-9)).sum()),
        "max_bank_lowering_m": (
            round(float(lowered[blend_land].max()), 3) if blend_land.any() else 0.0
        ),
    })
    if report["sea_samples_set_to_datum"]:
        report["reasons"].append("sea_samples_set_to_datum")
    if report["land_samples_raised"]:
        report["reasons"].append("coastal_land_below_sea_datum")
    if report["bank_samples_blended"]:
        report["reasons"].append("coastal_bank_blended")
    return [
        {**point, "elev": float(value)}
        for point, value in zip(dem_points, conditioned)
    ], report


def _condition_lake_dem(
    dem_points: list[dict[str, float]], flat_levels, sea_geometry=None,
) -> tuple[list[dict[str, float]], dict]:
    """Raise lake-bed samples to their still-water level.

    Lake and lagoon bathymetry would otherwise lower the model's Z origin and
    inflate its vertical range, exactly as seabed did before the sea datum.
    Components that touch the sea already take the datum and are skipped.
    """
    report = {
        "lakes_conditioned": 0,
        "bathymetry_samples_excluded": 0,
        "max_raise_m": 0.0,
    }
    lakes = [
        (polygon, level) for polygon, level in flat_levels
        if sea_geometry is None
        or sea_geometry.is_empty
        or polygon.intersection(sea_geometry).area <= 0
    ]
    if not lakes or not dem_points:
        return dem_points, report
    import numpy as np
    import shapely

    locations = shapely.points([
        (point["lon"], point["lat"]) for point in dem_points
    ])
    elevations = np.asarray([float(point["elev"]) for point in dem_points])
    conditioned = elevations.copy()
    touched = set()
    for index, (polygon, level) in enumerate(lakes):
        below = shapely.covers(polygon, locations) & (conditioned < level)
        if below.any():
            conditioned[below] = level
            touched.add(index)
    raised = conditioned != elevations
    report.update({
        "lakes_conditioned": len(touched),
        "bathymetry_samples_excluded": int(raised.sum()),
        "max_raise_m": (
            round(float((conditioned - elevations).max()), 3)
            if raised.any() else 0.0
        ),
    })
    if not raised.any():
        return dem_points, report
    return [
        {**point, "elev": float(value)}
        for point, value in zip(dem_points, conditioned)
    ], report
