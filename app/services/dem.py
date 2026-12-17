"""Sample elevations from the local 1° DEM tiles (``.hgt``)."""
from __future__ import annotations

import logging
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings
from .geo import BBoxMetrics, _haversine_m, _origin, dem_grid_res, lonlat_to_m
from .geometry_errors import FALLBACK, record

logger = logging.getLogger(__name__)



class DEMSource:
    """Elevation grids read from the local tiles.

    Not cached: sampling a 25 000-point grid from the memory-mapped tiles
    takes a few hundredths of a second.
    """
    # ── Public API ──────────────────────────────────────────────────
    def sample_grid(
        self, bbox: BBoxMetrics, resolution_m: float | None = None,
        max_points: int | None = None,
    ) -> list[dict[str, float]]:
        """Return a grid of ``{lat, lon, elev}`` within the bbox.

        The grid spans the full bbox at ``resolution_m`` spacing (default:
        ``lod``-dependent), within the limits of ``_grid_shape``. Cells are
        interpolated from the local tiles.
        """
        res = resolution_m or dem_grid_res(bbox.lod)
        pts = _grid_over_bbox(
            bbox.west, bbox.south, bbox.east, bbox.north, res, max_points
        )

        elevations = sample_tiles(pts)
        if elevations is None:
            return []
        out = [
            {"lat": lat, "lon": lon, "elev": round(elevation, 3)}
            for (lat, lon), elevation in zip(pts, elevations)
        ]
        return out


def tile_name(lat: int, lon: int) -> str:
    """SRTM name of the 1° tile whose south-west corner is (lat, lon)."""
    return (f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}")


_VOID = -32768


@lru_cache(maxsize=64)
def _open_tile(path: str) -> np.ndarray:
    size = int(round(math.sqrt(os.path.getsize(path) / 2)))
    return np.memmap(path, dtype=">i2", mode="r", shape=(size, size))


def forget_tiles() -> None:
    """Close the open tiles (after tiles are deleted or replaced)."""
    _open_tile.cache_clear()


def sample_tiles(pts: list[tuple[float, float]],
                 tiles_dir: Path | None = None) -> list[float] | None:
    """Bilinear elevations at ``(lat, lon)`` points from the local tiles.

    Tiles are grid-registered: row 0 is the north edge, the last row and
    column repeat the next tile's first. A tile marked ``<name>.none`` is one
    the source does not have (open sea) and reads as 0 m. Void samples are
    left out of the interpolation. None when a point has no tile or only
    voids around it.
    """
    tiles_dir = tiles_dir or settings.dem_tiles_dir
    if not pts:
        return []
    coords = np.asarray(pts, dtype=float)
    lats, lons = coords[:, 0], coords[:, 1]
    tile_lat = np.floor(lats).astype(int)
    tile_lon = np.floor(lons).astype(int)
    out = np.full(len(pts), np.nan)
    for la, lo in set(zip(tile_lat.tolist(), tile_lon.tolist())):
        sel = (tile_lat == la) & (tile_lon == lo)
        name = tile_name(la, lo)
        path = tiles_dir / f"{name}.hgt"
        if not path.exists():
            if (tiles_dir / f"{name}.none").exists():
                out[sel] = 0.0
                continue
            logger.warning("no DEM tile %s for a requested point", name)
            return None
        grid = _open_tile(str(path))
        last = grid.shape[0] - 1
        row = (la + 1 - lats[sel]) * last
        col = (lons[sel] - lo) * last
        r0 = np.clip(np.floor(row).astype(int), 0, last - 1)
        c0 = np.clip(np.floor(col).astype(int), 0, last - 1)
        fr, fc = row - r0, col - c0
        corners = [(grid[r0, c0], (1 - fr) * (1 - fc)), (grid[r0, c0 + 1], (1 - fr) * fc),
                   (grid[r0 + 1, c0], fr * (1 - fc)), (grid[r0 + 1, c0 + 1], fr * fc)]
        total = np.zeros(len(r0))
        weight = np.zeros(len(r0))
        for values, w in corners:
            valid = values != _VOID
            total += np.where(valid, values * w, 0.0)
            weight += np.where(valid, w, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[sel] = np.where(weight > 1e-9, total / np.maximum(weight, 1e-12), np.nan)
    if np.isnan(out).any():
        logger.warning("DEM tiles hold only voids around a requested point")
        return None
    return out.tolist()


def _grid_shape(
    west: float, south: float, east: float, north: float, res_m: float,
    max_points: int | None = None,
) -> tuple[int, int]:
    """Columns and rows of the DEM grid over the bbox.

    ``res_m`` spacing, but a side gets at most max(50, side / native
    spacing) samples: finer than the tiles only interpolates, and the
    50-sample floor keeps patches up to 1.5 km a side as they always were.
    The whole grid stays within ``max_points`` (the profile's
    ``terrain.grid_points``; ``settings.dem_max_points`` without one).
    """
    if res_m <= 0:
        res_m = 10.0
    # approximate degrees/metre at the centre latitude
    lat_mid = (south + north) / 2.0
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_mid))
    native = max(1e-6, settings.dem_native_spacing_m)

    def count(span_deg: float, m_per_deg: float) -> int:
        wanted = max(1, int(span_deg / (res_m / m_per_deg)))
        return min(wanted, max(50, int(span_deg * m_per_deg / native)))

    nx = count(east - west, m_per_deg_lon)
    ny = count(north - south, m_per_deg_lat)
    budget = settings.dem_max_points if max_points is None else max_points
    excess = nx * ny / max(1, budget)
    if excess > 1:
        nx = max(1, int(nx / math.sqrt(excess)))
        ny = max(1, int(ny / math.sqrt(excess)))
    return nx, ny


def dem_grid_points(bbox: BBoxMetrics, max_points: int | None = None) -> int:
    """Number of samples ``sample_grid(bbox)`` fetches."""
    nx, ny = _grid_shape(bbox.west, bbox.south, bbox.east, bbox.north,
                         dem_grid_res(bbox.lod), max_points)
    return nx * ny


def dem_grid_spacing_m(bbox: BBoxMetrics, max_points: int | None = None) -> float:
    """The real spacing of ``sample_grid(bbox)`` (the coarser axis), which
    the detail's nominal ``dem_res_m`` overstates on large patches."""
    nx, ny = _grid_shape(bbox.west, bbox.south, bbox.east, bbox.north,
                         dem_grid_res(bbox.lod), max_points)
    lat_mid = (bbox.south + bbox.north) / 2.0
    width = (bbox.east - bbox.west) * 111_320.0 * math.cos(math.radians(lat_mid))
    height = (bbox.north - bbox.south) * 111_320.0
    return max(width / nx, height / ny)


def _grid_over_bbox(
    west: float, south: float, east: float, north: float, res_m: float,
    max_points: int | None = None,
) -> list[tuple[float, float]]:
    """Return a (lat, lon) grid covering the bbox, shaped by ``_grid_shape``."""
    if res_m <= 0:
        res_m = 10.0
    lat_mid = (south + north) / 2.0
    nx, ny = _grid_shape(west, south, east, north, res_m, max_points)

    if nx == 1 and ny == 1:
        return [(lat_mid, (west + east) / 2.0)]

    xs = [west + (i + 0.5) * (east - west) / nx for i in range(nx)]
    ys = [south + (i + 0.5) * (north - south) / ny for i in range(ny)]
    return [(y, x) for y in ys for x in xs]


def flat_grid(bbox: BBoxMetrics, resolution_m: float | None = None,
              max_points: int | None = None) -> list[dict[str, float]]:
    """Return a DEM-shaped grid at zero elevation without contacting a DEM.

    Keeping the same cell-centred layout as ``sample_grid`` means the mesh
    pipeline can render a genuinely flat patch without a special geometry path.
    """
    res = resolution_m or dem_grid_res(bbox.lod)
    return [
        {"lat": lat, "lon": lon, "elev": 0.0}
        for lat, lon in _grid_over_bbox(bbox.west, bbox.south, bbox.east, bbox.north, res, max_points)
    ]


def exaggerate_dem(
    dem_points: list[dict[str, float]], factor: float, datum_m: float = 0.0,
) -> list[dict[str, float]]:
    """Scale heights about ``datum_m`` (the sea surface) by ``factor``.

    An affine map keeps flat surfaces flat, so the sea stays at the datum and
    lake levels derived later from the scaled grid remain level.  Everything
    that follows the terrain then follows the exaggerated surface.
    """
    if factor == 1.0:
        return dem_points
    return [
        {**point, "elev": datum_m + (float(point["elev"]) - datum_m) * factor}
        for point in dem_points
    ]


def _terrain_vertices(bbox: BBoxMetrics, origin, dem_points):
    """Return list of ``(x, y, z)`` in metres above the local min elevation."""
    min_elev = min(p["elev"] for p in dem_points)
    return [
        (
            lonlat_to_m(p["lon"], p["lat"], origin),
            p["elev"] - min_elev,
        )
        for p in dem_points
    ]


def _local_dem_interpolator(origin, dem_points, datum: float = 0.0):
    """Return a local-plane DEM sampler measured relative to its datum."""
    import numpy as np

    from scipy.spatial import cKDTree

    samples = [
        (*lonlat_to_m(point["lon"], point["lat"], origin),
         float(point["elev"]))
        for point in dem_points
    ]
    tree = cKDTree([(sx, sy) for sx, sy, _ in samples]) if samples else None

    def elevation(lon: float, lat: float) -> float:
        if not samples:
            return -datum
        x, y = lonlat_to_m(lon, lat, origin)
        k = min(9, len(samples))
        _distances, indices = tree.query((x, y), k=k)
        indices = [int(indices)] if k == 1 else [int(i) for i in indices]
        nearest = [samples[i] for i in indices]
        if len(nearest) < 3:
            return nearest[0][2] - datum
        design = np.asarray([[px, py, 1.0] for px, py, _ in nearest])
        values = np.asarray([z for _, _, z in nearest])
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        fitted = float(coefficients @ np.asarray([x, y, 1.0]))
        # A plane through nearly collinear samples extrapolates without
        # bound; keep the fit within the neighbours' range plus one spread.
        low, high = float(values.min()), float(values.max())
        spread = high - low
        return min(max(fitted, low - spread), high + spread) - datum

    return elevation


def _triangulated_dem_interpolator(origin, dem_points):
    """Return the same piecewise-planar DEM surface used by road meshes."""
    import numpy as np
    from scipy.spatial import Delaunay

    coordinates = np.asarray([
        lonlat_to_m(point["lon"], point["lat"], origin)
        for point in dem_points
    ])
    values = np.asarray([float(point["elev"]) for point in dem_points])
    fallback = _local_dem_interpolator(origin, dem_points)
    if len(coordinates) < 3:
        return fallback
    try:
        triangulation = Delaunay(coordinates)
    except Exception as exc:
        record("terrain", exc, outcome=FALLBACK)
        return fallback

    def elevation(lon: float, lat: float) -> float:
        point = np.asarray(lonlat_to_m(lon, lat, origin))
        simplex = int(triangulation.find_simplex(point))
        if simplex < 0:
            return fallback(lon, lat)
        transform = triangulation.transform[simplex]
        first = transform[:2].dot(point - transform[2])
        weights = np.asarray([first[0], first[1], 1.0 - first.sum()])
        return float(weights.dot(values[triangulation.simplices[simplex]]))

    return elevation


def _add_patch_corners(
    bbox: BBoxMetrics, dem_points: list[dict[str, float]]
) -> list[dict[str, float]]:
    """Extend a cell-centred DEM to every point needed on the crop boundary.

    Copying the nearest DEM value to the four corners produces artificial
    diagonal ridges at the edge of the model.  Instead, locally fit the DEM
    plane at each boundary point.  Edge points are added for every grid row
    and column so Delaunay cannot bridge the crop with a large corner fan.
    """
    if not dem_points:
        return []
    existing = {
        (round(point["lon"], 12), round(point["lat"], 12))
        for point in dem_points
    }
    # Rows and columns of the grid; points added by conditioning (river
    # channels, breaklines) carry "added" and are not rows of their own.
    lons = sorted({point["lon"] for point in dem_points if not point.get("added")})
    lats = sorted({point["lat"] for point in dem_points if not point.get("added")})
    targets = (
        [(lon, bbox.south) for lon in lons]
        + [(lon, bbox.north) for lon in lons]
        + [(bbox.west, lat) for lat in lats]
        + [(bbox.east, lat) for lat in lats]
        + [
            (bbox.west, bbox.south),
            (bbox.east, bbox.south),
            (bbox.east, bbox.north),
            (bbox.west, bbox.north),
        ]
    )
    origin = _origin(bbox)
    extrapolated_elevation = _local_dem_interpolator(origin, dem_points)

    boundary = []
    for lon, lat in targets:
        key = (round(lon, 12), round(lat, 12))
        if key in existing:
            continue
        existing.add(key)
        boundary.append({
            "lon": lon,
            "lat": lat,
            "elev": extrapolated_elevation(lon, lat),
        })
    return dem_points + boundary


def _nearest_dem_elevation(
    lon: float, lat: float, dem_points: list[dict[str, float]]
) -> float:
    """Return a deterministic local elevation for a bridge profile anchor."""
    point = min(
        dem_points,
        key=lambda sample: _haversine_m(
            lon, lat, sample["lon"], sample["lat"]
        ),
    )
    return float(point["elev"])
