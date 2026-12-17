"""Geographic helpers: bounding boxes, meters conversions, LOD selection."""
from __future__ import annotations

import math
import copy
from dataclasses import dataclass
from typing import Literal

from ..config import settings
from . import LOD  # type: ignore

EARTH_RADIUS_M = 6_371_000.0


def lonlat_to_m(lon: float, lat: float, origin: tuple[float, float]) -> tuple[float, float]:
    """Web-Mercator-ish local meters relative to `origin` (lon, lat).

    Good-enough for sub-kilometre boxes; avoids importing a projection lib.
    """
    origin_lon, origin_lat = origin
    x = math.radians(lon - origin_lon) * EARTH_RADIUS_M * math.cos(math.radians(origin_lat))
    y = math.radians(lat - origin_lat) * EARTH_RADIUS_M
    return x, y


def bbox_m_size(west: float, south: float, east: float, north: float) -> tuple[float, float, float]:
    """Return (width_m, height_m, diagonal_m) of the bbox at its centre lat."""
    lat_mid = (south + north) / 2.0
    dlon = math.radians(east - west)
    dlat = math.radians(north - south)
    width = dlon * EARTH_RADIUS_M * math.cos(math.radians(lat_mid))
    height = dlat * EARTH_RADIUS_M
    diagonal = math.hypot(width, height)
    return width, height, diagonal


def bbox_area_m2(west: float, south: float, east: float, north: float) -> float:
    width, height, _ = bbox_m_size(west, south, east, north)
    return width * height


def pick_lod(diagonal_m: float) -> LOD:
    """Fallback for callers without a print scale; the API uses lod_for_scale."""
    if diagonal_m < 1000:
        return "high"
    if diagonal_m <= 2500:
        return "med"
    return "low"


def lod_for_scale(mm_per_m: float) -> LOD:
    """Detail for a print scale: what still shows at about a millimetre.

    High (10 m grid, no simplification) up to 1:10 000, medium (20 m, 2 m)
    up to 1:25 000, low (50 m, 10 m) beyond. The same rule is in main.js.
    """
    denominator = 1000.0 / mm_per_m
    if denominator <= 10_000:
        return "high"
    if denominator <= 25_000:
        return "med"
    return "low"


def dem_grid_res(lod: LOD) -> float:
    return {
        "high": settings.dem_grid_res_high_m,
        "med": settings.dem_grid_res_med_m,
        "low": settings.dem_grid_res_low_m,
    }[lod]


def polygon_simplify_tolerance(lod: LOD) -> float | None:
    if lod == "high":
        return None
    if lod == "med":
        return 2.0
    return 10.0


@dataclass(frozen=True)
class BBoxMetrics:
    west: float
    south: float
    east: float
    north: float
    width_m: float
    height_m: float
    diagonal_m: float
    area_m2: float
    lod: LOD
    dem_res_m: float
    # Real spacing of the fetched terrain grid, when known (main sets it).
    grid_spacing_m: float | None = None

    @classmethod
    def from_bbox(cls, west: float, south: float, east: float, north: float,
                  lod: LOD | None = None) -> "BBoxMetrics":
        w, h, d = bbox_m_size(west, south, east, north)
        lod_val = lod or pick_lod(d)
        return cls(
            west=west, south=south, east=east, north=north,
            width_m=w, height_m=h, diagonal_m=d,
            area_m2=w * h,
            lod=lod_val,
            dem_res_m=dem_grid_res(lod_val),
        )


def feature_step_m(bbox: "BBoxMetrics", fine_step_m: float) -> float:
    """Spacing of the points added to the terrain along rivers, roads and
    breaklines: ``fine_step_m`` as the detail sets it, but half the real
    terrain grid once that is coarser than twice the DEM's own spacing (large
    patches), where finer points would outnumber the grid many times over."""
    spacing = getattr(bbox, "grid_spacing_m", None)
    if spacing and spacing > 2 * settings.dem_native_spacing_m:
        return max(fine_step_m, spacing / 2.0)
    return fine_step_m


def patch_bbox(center_lon: float, center_lat: float, width_m: float,
               height_m: float, rotation_deg: float) -> tuple[float, float, float, float]:
    """Axis-aligned lon/lat envelope of a rotated rectangular patch."""
    angle = math.radians(rotation_deg)
    half_x = (abs(math.cos(angle)) * width_m + abs(math.sin(angle)) * height_m) / 2
    half_y = (abs(math.sin(angle)) * width_m + abs(math.cos(angle)) * height_m) / 2
    dlat = math.degrees(half_y / EARTH_RADIUS_M)
    dlon = math.degrees(half_x / (EARTH_RADIUS_M * math.cos(math.radians(center_lat))))
    return center_lon - dlon, center_lat - dlat, center_lon + dlon, center_lat + dlat


def patch_metrics(patch, lod: LOD | None = None) -> BBoxMetrics:
    west, south, east, north = patch_bbox(
        patch.center.lon, patch.center.lat, patch.width_m, patch.height_m,
        patch.rotation_deg,
    )
    metrics = BBoxMetrics.from_bbox(west, south, east, north, lod)
    diagonal = math.hypot(patch.width_m, patch.height_m)
    return BBoxMetrics(
        west=west, south=south, east=east, north=north,
        width_m=patch.width_m, height_m=patch.height_m,
        diagonal_m=diagonal, area_m2=patch.width_m * patch.height_m,
        lod=lod or pick_lod(diagonal), dem_res_m=dem_grid_res(lod or pick_lod(diagonal)),
    )


def _normalised_lonlat(lon: float, lat: float, patch) -> tuple[float, float]:
    """Rotate geography into the patch frame so the existing mesher stays rectangular."""
    origin = (patch.center.lon, patch.center.lat)
    x, y = lonlat_to_m(lon, lat, origin)
    angle = math.radians(patch.rotation_deg)
    local_x = x * math.cos(angle) - y * math.sin(angle)
    local_y = x * math.sin(angle) + y * math.cos(angle)
    out_lon = patch.center.lon + math.degrees(
        local_x / (EARTH_RADIUS_M * math.cos(math.radians(patch.center.lat)))
    )
    out_lat = patch.center.lat + math.degrees(local_y / EARTH_RADIUS_M)
    return out_lon, out_lat


def normalise_patch_data(patch, osm: dict, dem_points: list[dict]) -> tuple[dict, list[dict]]:
    """Return copied OSM/DEM data rotated into an axis-aligned patch frame."""
    transformed = copy.deepcopy(osm)

    def coordinates(value):
        if value and isinstance(value[0], (int, float)):
            lon, lat = _normalised_lonlat(float(value[0]), float(value[1]), patch)
            return [lon, lat, *value[2:]]
        return [coordinates(item) for item in value]

    for feature in transformed.get("features", []):
        geometry = feature.get("geometry") or {}
        if geometry.get("coordinates") is not None:
            geometry["coordinates"] = coordinates(geometry["coordinates"])
    transformed_dem = []
    for point in dem_points:
        lon, lat = _normalised_lonlat(point["lon"], point["lat"], patch)
        transformed_dem.append({**point, "lon": lon, "lat": lat})
    return transformed, transformed_dem


def axis_aligned_patch_metrics(patch, lod: LOD | None = None) -> BBoxMetrics:
    dlat = math.degrees((patch.height_m / 2) / EARTH_RADIUS_M)
    dlon = math.degrees((patch.width_m / 2) / (
        EARTH_RADIUS_M * math.cos(math.radians(patch.center.lat))))
    diagonal = math.hypot(patch.width_m, patch.height_m)
    lod_value = lod or pick_lod(diagonal)
    return BBoxMetrics(
        west=patch.center.lon - dlon, south=patch.center.lat - dlat,
        east=patch.center.lon + dlon, north=patch.center.lat + dlat,
        width_m=patch.width_m, height_m=patch.height_m,
        diagonal_m=diagonal, area_m2=patch.width_m * patch.height_m,
        lod=lod_value, dem_res_m=dem_grid_res(lod_value),
    )


def _origin(bbox: BBoxMetrics) -> tuple[float, float]:
    return ((bbox.west + bbox.east) / 2.0, (bbox.south + bbox.north) / 2.0)


def _metric_factors(origin) -> "np.ndarray":
    import numpy as np

    return np.array([
        math.radians(1.0) * EARTH_RADIUS_M * math.cos(math.radians(origin[1])),
        math.radians(1.0) * EARTH_RADIUS_M,
    ])


def _geometry_to_metric(geometry, origin):
    """Project a lon/lat Shapely geometry to local metres around ``origin``.

    Vectorised, so empty parts stay ``(0, 2)`` arrays (a per-coordinate list
    would collapse to 1-D and make ``shapely.transform`` raise).  Matches
    :func:`lonlat_to_m`.
    """
    import numpy as np
    import shapely

    factors = _metric_factors(origin)
    offset = np.array(origin, dtype=float)
    return shapely.transform(geometry, lambda coords: (coords - offset) * factors)


def _geometry_to_lonlat(geometry, origin):
    """Inverse of :func:`_geometry_to_metric`."""
    import numpy as np
    import shapely

    factors = _metric_factors(origin)
    offset = np.array(origin, dtype=float)
    return shapely.transform(geometry, lambda coords: coords / factors + offset)


def _expand_outline(geometry, distance_m: float, origin, patch):
    """Offset a lon/lat outline outward by ``distance_m`` metres.

    The offset is made in local metres and clipped to the patch, so a hole
    still ends flush with the patch edge.  Arcs are inscribed polygons, so the
    radius is raised to keep the clearance at least ``distance_m``.
    """
    quad_segs = 8
    metric = _geometry_to_metric(geometry, origin)
    grown = metric.buffer(
        distance_m / math.cos(math.pi / (4 * quad_segs)), quad_segs=quad_segs
    )
    expanded = _geometry_to_lonlat(grown, origin)
    return expanded.intersection(patch)


def _haversine_m(lon1, lat1, lon2, lat2):
    R = 6_371_000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))
