"""Runtime configuration. All values overridable via environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    p = Path(v) if v else default
    return p


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # --- API ---
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = ("http://localhost:8000", "http://127.0.0.1:8000")

    # --- Regions (OSM extracts and DEM tiles kept on this computer) ---
    regions_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "regions")
    catalogue_url: str = "https://download.geofabrik.de/index-v1.json"
    # Mapzen/Skadi 1-arc-second tiles; {lat} is e.g. N45, {name} N45E010.
    dem_tile_url: str = (
        "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{lat}/{name}.hgt.gz"
    )
    # Free space a new region must leave (until changed on the Regions page).
    disk_margin_bytes: int = 10 * 10**9

    # --- DEM ---
    dem_grid_res_high_m: float = 10.0
    dem_grid_res_med_m: float = 20.0
    dem_grid_res_low_m: float = 50.0
    # Large patches: a side gets at most max(50, side / dem_native_spacing_m)
    # samples (the tiles are 1 arc-second, about 30 m; finer only
    # interpolates), and the grid at most dem_max_points in all, which keeps
    # the tiles' own spacing up to about 4.7 × 4.7 km.
    dem_native_spacing_m: float = 30.0
    dem_max_points: int = 25_000
    # Directory holding the .hgt tiles of every region.
    dem_tiles_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "dem")

    # --- Export ---
    downloads_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "downloads")
    # Exported files are deleted this long after they were written.
    exports_keep_s: int = 60 * 60 * 24 * 7

    # --- Saved profiles and patches ---
    library_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "library")

    # --- Cache ---
    cache_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR / "cache")
    cache_ttl_extract_s: int = 60 * 60 * 24
    cache_ttl_osm_s: int = 60 * 60 * 24 * 7

    # --- Limits ---
    # Longest side of a patch: from a town block to a mountain range. Large
    # patches are only practical with few layers; /estimate warns first.
    max_patch_side_m: float = 100_000.0


def _build_settings() -> Settings:
    return Settings(
        host=_env("PP_HOST", "127.0.0.1") or "127.0.0.1",
        port=_env_int("PP_PORT", 8000),
        regions_dir=_env_path("PP_REGIONS_DIR", DEFAULT_DATA_DIR / "regions"),
        disk_margin_bytes=int(_env_float("PP_DISK_MARGIN_GB", 10.0) * 10**9),
        dem_max_points=_env_int("PP_DEM_MAX_POINTS", 25_000),
        dem_tiles_dir=_env_path("PP_DEM_TILES_DIR", DEFAULT_DATA_DIR / "dem"),
        downloads_dir=_env_path("PP_DOWNLOADS_DIR", DEFAULT_DATA_DIR / "downloads"),
        cache_dir=_env_path("PP_CACHE_DIR", DEFAULT_DATA_DIR / "cache"),
        library_dir=_env_path("PP_LIBRARY_DIR", DEFAULT_DATA_DIR / "library"),
    )


settings = _build_settings()

# Ensure directories exist at import time so downstream code can write freely
settings.downloads_dir.mkdir(parents=True, exist_ok=True)
settings.cache_dir.mkdir(parents=True, exist_ok=True)
