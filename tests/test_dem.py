"""Unit tests for the DEM tiles and grid (no network)."""
from dataclasses import replace

import numpy as np
import pytest

from app.config import settings
from app.services.dem import DEMSource, forget_tiles, sample_tiles
from app.services.geo import BBoxMetrics


def _tile(folder, name="N45E010", size=5, fill=None):
    """A grid-registered tile whose height is 100 × row + column."""
    rows = np.arange(size)[:, None] * 100 + np.arange(size)[None, :]
    data = rows if fill is None else fill(rows)
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.hgt").write_bytes(data.astype(">i2").tobytes())
    forget_tiles()
    return folder


def test_tiles_are_read_bilinearly_from_the_north_west_corner(tmp_path):
    tiles = _tile(tmp_path / "dem")
    # 4 intervals a side: row 0 is 46°N, column 0 is 10°E.
    values = sample_tiles([(45.9999999, 10.0), (45.0, 10.9999999), (45.875, 10.125),
                           (45.5, 10.5)], tiles)
    assert values == pytest.approx([0.0, 404.0, 50.5, 202.0], abs=1e-3)
    # 46°N itself is the next tile's south edge.
    assert sample_tiles([(46.0, 10.5)], tiles) is None


def test_points_on_a_tile_edge_use_that_tile(tmp_path):
    tiles = _tile(tmp_path / "dem")
    assert sample_tiles([(45.0, 10.999999)], tiles) == pytest.approx([404.0], abs=1e-3)


def test_voids_are_left_out_of_the_interpolation(tmp_path):
    def with_void(rows):
        rows = rows.copy()
        rows[0, 1] = -32768
        return rows
    tiles = _tile(tmp_path / "dem", fill=with_void)
    # Between (0,0)=0, (0,1)=void, (1,0)=100, (1,1)=101: the void gets no weight.
    value = sample_tiles([(45.875, 10.125)], tiles)[0]
    assert value == pytest.approx((0 * .25 + 100 * .25 + 101 * .25) / .75)


def test_a_tile_the_source_lacks_reads_as_sea_level(tmp_path):
    tiles = tmp_path / "dem"
    tiles.mkdir()
    (tiles / "N40E010.none").touch()
    assert sample_tiles([(40.5, 10.5)], tiles) == [0.0]


def test_a_point_without_tile_has_no_terrain(tmp_path):
    tiles = _tile(tmp_path / "dem")
    assert sample_tiles([(45.5, 10.5), (47.5, 10.5)], tiles) is None


def test_sample_grid_reads_the_tiles(tmp_path, monkeypatch):
    tiles = _tile(tmp_path / "dem", size=3601, fill=lambda rows: np.full_like(rows, 7))
    monkeypatch.setattr("app.services.dem.settings", replace(settings, dem_tiles_dir=tiles))
    dem = DEMSource()
    bbox = BBoxMetrics.from_bbox(10.1, 45.1, 10.11, 45.11, "high")
    result = dem.sample_grid(bbox)
    assert len(result) > 100
    assert {p["elev"] for p in result} == {7.0}


def test_sample_grid_does_not_create_flat_terrain_without_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr("app.services.dem.settings",
                        replace(settings, dem_tiles_dir=tmp_path / "none"))
    dem = DEMSource()
    assert dem.sample_grid(
        BBoxMetrics.from_bbox(-0.1325, 51.4965, -0.1298, 51.4977, "high")
    ) == []


def _square(side_m, lat=39.0):
    """A bbox of side_m metres on each side, as the grid's degree maths sees it."""
    import math
    half_lat = side_m / 2 / 111_320.0
    half_lon = side_m / 2 / (111_320.0 * math.cos(math.radians(lat)))
    return 9.0 - half_lon, lat - half_lat, 9.0 + half_lon, lat + half_lat


@pytest.mark.parametrize("side_m, res_m, expected", [
    (500, 10, 50),      # small patch: the detail's spacing
    (1500, 20, 50),     # up to 1.5 km a side: 50 samples
    (3000, 20, 100),    # larger: the tiles' own 30 m
    (3000, 50, 60),     # a coarser detail keeps its spacing
])
def test_grid_keeps_usual_patches_and_reaches_native_spacing_on_large_ones(side_m, res_m, expected):
    from app.services.dem import _grid_shape
    nx, ny = _grid_shape(*_square(side_m), res_m)
    assert abs(nx - expected) <= 1 and abs(ny - expected) <= 1


def test_grid_stays_within_the_point_budget():
    from app.services.dem import _grid_shape
    nx, ny = _grid_shape(*_square(9000), 20)
    assert nx * ny <= settings.dem_max_points
    assert nx * ny > 0.95 * settings.dem_max_points


def test_reported_spacing_is_the_real_one():
    from app.services.dem import dem_grid_spacing_m
    assert dem_grid_spacing_m(BBoxMetrics.from_bbox(*_square(500), "high")) == pytest.approx(10, rel=0.05)
    assert dem_grid_spacing_m(BBoxMetrics.from_bbox(*_square(3000), "med")) == pytest.approx(30, rel=0.05)


def test_the_profile_point_budget_sets_the_grid_on_large_patches():
    from app.services.dem import _grid_shape
    bbox = _square(100_000)
    nx, ny = _grid_shape(*bbox, 50, 100_000)
    assert 0.95 * 100_000 < nx * ny <= 100_000
    nx, ny = _grid_shape(*bbox, 50)
    assert nx * ny <= settings.dem_max_points
