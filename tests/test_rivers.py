"""Monotone river profiles (B): water never flows uphill."""
import math

import numpy as np
import pytest

from app.render_profiles import RenderProfile
from app.services.mesh import build_full_mesh
from app.services.terrain import condition_dem_to_water
from app.services.rivers import _fit_with_anchors, fit_non_increasing
from tests.helpers import Frame, make_scene, part

HALF = 100.0


def _valley(bump_m=8.0):
    """Ground falling 5 % to the east, with a bump (a bridge in the DEM) mid-way."""
    return lambda x, y: 20.0 - 0.05 * x + bump_m * math.exp(-(x * x) / (2 * 15.0 ** 2))


def _conditioned(frame, scene, river_profile="monotone", ground=None):
    bbox = frame.square_bbox(HALF)
    dem = frame.dem(ground or _valley(), -HALF, -HALF, HALF, HALF, 20)
    defaults = RenderProfile(water={"river_profile": river_profile}).mesh_settings(0.2)
    points, stats, _defaults = condition_dem_to_water(bbox, dem, scene, defaults, include_sea=False)
    return bbox, dem, points, stats


def _along(frame, bbox, points, y=0.0):
    z = frame.surface(bbox, points)
    return np.asarray([z(x, y) for x in np.arange(-90.0, 91.0, 5.0)])


def test_the_fit_never_rises_and_keeps_the_mean():
    values = np.array([10.0, 9.0, 12.0, 8.0, 7.0, 7.5, 3.0])
    fitted = fit_non_increasing(values)
    assert np.all(np.diff(fitted) <= 1e-12)
    assert fitted.sum() == pytest.approx(values.sum())
    assert fit_non_increasing([5.0, 4.0, 3.0]).tolist() == [5.0, 4.0, 3.0]


def test_anchors_bound_the_runs_beside_them():
    profile, conflicts = _fit_with_anchors(np.array([9.0, 8.0, 2.0, 1.0, 0.5]), {2: 5.0})
    assert profile.tolist() == [9.0, 8.0, 5.0, 1.0, 0.5]
    profile, _ = _fit_with_anchors(np.array([3.0, 4.0, 9.0, 1.0]), {2: 5.0})
    assert profile[:2].tolist() == [5.0, 5.0] and conflicts == 0


@pytest.mark.parametrize("mode, rises", [("monotone", False), ("terrain", True)])
def test_a_stream_over_a_bump_flows_downhill(mode, rises):
    frame = Frame(10.0, 45.0)
    stream = frame.line([(-95, 0), (95, 0)], waterway="stream")
    bbox, dem, points, stats = _conditioned(frame, make_scene(stream), mode)

    heights = _along(frame, bbox, points)
    assert (np.diff(heights).max() > 0.5) == rises
    if mode == "monotone":
        report = stats["rivers"]
        assert report["strokes"] == 1 and report["uphill_before_m"] > 5.0
        assert report["added_points"] > 0
        # Added points are flagged and the grid is still all there.
        assert sum(1 for p in points if not p.get("added")) == len(dem)
        assert all(p["added"] for p in points[len(dem):])


def test_a_stream_drawn_against_the_slope_stays_level_instead_of_climbing():
    frame = Frame(10.0, 45.0)
    upstream = frame.line([(95, 0), (-95, 0)], waterway="stream")  # flows west, uphill
    bbox, _dem, points, _stats = _conditioned(frame, make_scene(upstream), ground=_valley(0.0))
    heights = _along(frame, bbox, points)[::-1]  # in flow direction
    assert np.diff(heights).max() < 1e-6


def test_a_tributary_never_ends_below_the_river_it_joins():
    frame = Frame(10.0, 45.0)
    river = frame.line([(-95, 0), (0, 0), (95, 0)], waterway="river", name="Main")
    # Its DEM is far below the river where it joins: it is held at the river.
    tributary = frame.line([(0, 95), (0, 0)], waterway="stream")
    ditch = lambda x, y: _valley(0.0)(x, y) - (6.0 if abs(x) < 8 and y > 10 else 0.0)
    bbox, _dem, points, stats = _conditioned(frame, make_scene(river, tributary), ground=ditch)

    assert stats["rivers"]["strokes"] == 2 and stats["rivers"]["anchored_samples"] >= 1

    z = frame.surface(bbox, points)
    junction = z(0, 0)
    along_tributary = [z(0, y) for y in np.arange(90.0, 0.0, -5.0)]
    assert min(along_tributary) >= junction - 1e-6
    assert np.diff(along_tributary).max() < 1e-6


def test_the_printed_river_surface_never_rises_downstream():
    frame = Frame(10.0, 45.0)
    stream = frame.line([(-95, 0), (95, 0)], waterway="river", width=12)
    bbox, dem = frame.square_bbox(HALF), frame.dem(_valley(), -HALF, -HALF, HALF, HALF, 20)
    profile = RenderProfile()
    mesh, stats = build_full_mesh(bbox, dem, make_scene(stream), scale=0.2, include_buildings=False,
                                  render_defaults=profile.mesh_settings(0.2))

    water = part(mesh, "water")
    top = water.triangles_center[water.face_normals[:, 2] > 0.5]
    order = np.argsort(top[:, 0])
    bins = np.array_split(top[order], 12)
    levels = [b[:, 2].max() for b in bins if len(b)]
    assert np.diff(levels).max() < 0.01  # mm
    assert stats["rivers"]["max_lowering_m"] > 3.0


def test_a_river_that_leaves_the_patch_and_comes_back_keeps_falling():
    frame = Frame(10.0, 45.0)
    # East along y = -50, out of the patch, back west along y = 50, where the
    # DEM is higher (the river turns around a hill outside the patch).
    river = frame.line([(-95, -50), (150, -50), (150, 50), (-95, 50)], waterway="stream")
    ground = lambda x, y: 20.0 + 0.1 * y
    bbox, _dem, points, stats = _conditioned(frame, make_scene(river), ground=ground)

    assert stats["rivers"]["strokes"] == 1
    first = _along(frame, bbox, points, y=-50.0)
    second = _along(frame, bbox, points, y=50.0)[::-1]  # flowing west
    assert second.max() <= first.min() + 1e-6
