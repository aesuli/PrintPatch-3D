"""Terrain breaklines (B): steps at cliffs, retaining walls and embankments,
earthworks beside roads and railways."""
import math

import pytest

from app.render_profiles import RenderProfile
from app.services.breaklines import condition_dem_to_breaklines
from app.services.buildings import condition_dem_to_buildings
from app.services.osm import OSMSource
from app.services.scene import semantic_rule
from tests.helpers import Frame, make_scene

HALF = 100.0


def _smeared_step(x, y):
    """50 m to the west, 20 m to the east, smeared over about 60 m."""
    return 20.0 + 30.0 / (1.0 + math.exp(x / 10.0))


def _conditioned(scene, ground, step=10.0, **terrain):
    frame = Frame(10.0, 45.0)
    bbox = frame.square_bbox(HALF)
    dem = frame.dem(ground, -HALF, -HALF, HALF, HALF, step)
    defaults = RenderProfile(terrain=terrain).mesh_settings(0.2)
    points, report = condition_dem_to_breaklines(bbox, dem, scene, defaults)
    return frame, frame.surface(bbox, points), report, points, dem


@pytest.mark.parametrize("north", [True, False])
def test_a_cliff_takes_the_whole_drop_at_its_line(north):
    frame = Frame(10.0, 45.0)
    ends = [(0, -80), (0, 80)] if north else [(0, 80), (0, -80)]  # either direction
    cliff = frame.line(ends, natural="cliff")
    _frame, z, report, points, dem = _conditioned(make_scene(cliff), _smeared_step)

    # The top keeps its own gentle slope to the edge.
    assert z(-1.0, 0) == pytest.approx(z(-25.0, 0), abs=1.5)
    assert z(-1.0, 0) - z(1.0, 0) > 20.0  # most of the drop is at the line
    assert z(40.0, 0) == pytest.approx(_smeared_step(40.0, 0), abs=0.5)  # beyond the reach: the DEM
    assert report["lines"] == {"cliffs": 1} and report["max_step_m"] > 20.0
    assert sum(1 for p in points if not p.get("added")) == len(dem)


def test_a_mapped_height_deeper_than_the_dem_lowers_the_foot():
    frame = Frame(10.0, 45.0)
    cliff = frame.line([(0, -80), (0, 80)], natural="cliff", height=45)
    _frame, z, report, _points, _dem = _conditioned(make_scene(cliff), _smeared_step)

    assert z(-1.0, 0) - z(1.0, 0) > 40.0
    assert report["height_tags_used"] == 1


def test_terraced_retaining_walls_each_keep_their_own_step():
    frame = Frame(10.0, 45.0)
    # Three walls 12 m apart down a slope falling east 1 m per metre.
    walls = [frame.line([(x, -80), (x, 80)], barrier="retaining_wall") for x in (-12, 0, 12)]
    ground = lambda x, y: 50.0 - x
    _frame, z, report, _points, _dem = _conditioned(make_scene(*walls), ground, step=2.0)

    assert report["reach_narrowed"] > 0
    # The middle wall has terraces both sides: the slope becomes its step.
    assert z(-1.0, 0) - z(1.0, 0) > 10.0
    # The outer ones keep the hillside on their open side.
    for x in (-12, 12):
        assert z(x - 1.0, 0) - z(x + 1.0, 0) > 3.0
    # Between walls the terrace is nearly level.
    assert abs(z(-4.0, 0) - z(-8.0, 0)) < 1.5


def test_a_wall_on_an_even_hillside_adds_no_cliff():
    frame = Frame(10.0, 45.0)
    wall = frame.line([(0, -80), (0, 80)], barrier="retaining_wall")
    ground = lambda x, y: 50.0 - 0.5 * x
    _frame, z, report, _points, _dem = _conditioned(make_scene(wall), ground, step=5.0)

    assert report["max_step_m"] < 0.5
    assert z(-1.0, 0) - z(1.0, 0) < 1.5


@pytest.mark.parametrize("kind, sign", [("embankment", 1), ("cutting", -1)])
def test_earthworks_slope_from_the_way_to_the_ground(kind, sign):
    frame = Frame(10.0, 45.0)
    road = frame.line([(-80, 0), (80, 0)], highway="primary", width=8, **{kind: "yes"})
    # The DEM smears a 5 m bank (or trench) under the road over about 30 m.
    ground = lambda x, y: 10.0 + sign * 5.0 * math.exp(-(y * y) / (2 * 10.0 ** 2))
    _frame, z, report, _points, _dem = _conditioned(make_scene(road), ground, step=2.0)

    top = z(0, 0)
    assert z(0, 3.5) == pytest.approx(top, abs=0.05)  # flat across the way
    slope = math.tan(math.radians(34.0))
    assert z(0, 4.0 + 3.0) == pytest.approx(top - sign * 3.0 * slope, abs=0.3)
    assert z(0, 30.0) == pytest.approx(ground(0, 30.0), abs=0.2)
    assert report["lines"] == {"earthworks": 1}


def test_switched_off_breaklines_leave_the_dem_alone():
    frame = Frame(10.0, 45.0)
    cliff = frame.line([(0, -80), (0, 80)], natural="cliff")
    _frame, _z, report, points, dem = _conditioned(make_scene(cliff), _smeared_step, breakline_cliffs=False)
    assert report["lines"] == {} and points == dem


def test_embankments_are_breaklines_not_water_structures():
    assert semantic_rule({"man_made": "embankment"}).scene_type == "Breakline"
    assert semantic_rule({"natural": "cliff"}).scene_type == "Breakline"
    assert semantic_rule({"man_made": "dyke"}).scene_type == "LandmarkStructure"


def test_open_cliff_ways_survive_extraction():
    out = OSMSource._normalise_elements([{
        "type": "way", "id": 1, "tags": {"natural": "cliff"},
        "geometry": [{"lon": 9.0, "lat": 39.0}, {"lon": 9.001, "lat": 39.0}],
    }])
    assert [f["geometry"]["type"] for f in out] == ["LineString"]


def _with_buildings(scene, ground, step=5.0):
    frame = Frame(10.0, 45.0)
    bbox = frame.square_bbox(HALF)
    dem = frame.dem(ground, -HALF, -HALF, HALF, HALF, step)
    defaults = RenderProfile().mesh_settings(0.2)
    points, stats, _plan = condition_dem_to_buildings(bbox, dem, scene, defaults)
    return frame.surface(bbox, points), stats


def test_a_building_on_top_of_a_wall_does_not_lift_its_foot():
    frame = Frame(10.0, 45.0)
    cliff = frame.line([(0, -80), (0, 80)], natural="cliff")
    house = frame.area((-14, -10, -3, 10), 1, building="house", height=6)
    z, stats = _with_buildings(make_scene(cliff, house), _smeared_step)

    assert stats["building_pads"]["levelling"]["held_by_breaklines"] > 0
    assert z(-1.0, 0) - z(1.0, 0) > 20.0  # the pad's blend stops at the wall
    assert z(3.0, 0) < 25.0


def test_breaklines_read_the_rebuilt_ground_not_the_rooftops():
    frame = Frame(10.0, 45.0)
    wall = frame.line([(0, -80), (0, 80)], barrier="retaining_wall")
    # A block of flats on the low side, where the wall's reach reads the
    # ground: in a surface model its roof is 25 m above the street.
    flats = frame.area((30, -40, 70, 40), 1, building="apartments", height=25)
    roof = lambda x, y: _smeared_step(x, y) + (25.0 if 30 <= x <= 70 and abs(y) <= 40 else 0.0)
    z, stats = _with_buildings(make_scene(wall, flats), roof)

    assert stats["breaklines"]["lines"] == {"retaining_walls": 1}
    # Read before the rebuild, the foot was the roof (46 m) and the step 1 m.
    assert z(1.0, 0) < 32.0
    assert z(-1.0, 0) - z(1.0, 0) > 15.0
