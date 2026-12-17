"""Road junctions: square ends at junctions, rounded inner corners."""
import math

from shapely.geometry import Point, Polygon, shape

from app.services.mesh import build_full_mesh
from app.services.surfaces import _surface_zones
from app.services.transport import _taper_outline_exits
from tests.helpers import Frame, make_scene
from app.render_profiles import MeshSettings

F = Frame(12.5, 41.9)
ll, way = F.ll, F.line
BBOX = F.square_bbox(60.0)


def at(x, y):
    return Point(*ll(x, y))

def t_junction(radius=4.0):
    features = [
        # 10 m main road passing through the junction node at (0, 0).
        way([(-50, 0), (0, 0), (50, 0)], highway="primary", width="10"),
        # 6 m side road ending on it.
        way([(0, 0), (0, 50)], highway="residential", width="6"),
    ]
    return _surface_zones(
        BBOX, make_scene(*features),
        render_defaults=MeshSettings(junction_corner_radius_m=radius, sidewalks="off"),
    )["road"]


def test_side_road_end_stays_inside_the_road_it_joins():
    features = [
        way([(-50, 0), (0, 0), (50, 0)], highway="service", width="4"),
        way([(0, 0), (0, 50)], highway="primary", width="8"),
    ]
    road = _surface_zones(
        BBOX, make_scene(*features), render_defaults=MeshSettings(sidewalks="off"),
    )["road"]
    # Before, the 8 m road's round end bulged 2 m past the far edge of the
    # 4 m road it ends on. A square end stops at the centre line.
    assert not road.covers(at(0, -3.0))
    assert road.covers(at(0, -1.9))


def test_junction_inner_corners_are_rounded_with_the_radius():
    road = t_junction(radius=4.0)
    # Inner corner at (3, 5); the fillet arc is centred at (7, 9).
    for side in (1, -1):
        assert road.covers(at(side * 3.5, 5.5))
        assert not road.covers(at(side * 6.5, 8.5))


def test_zero_radius_keeps_sharp_corners():
    road = t_junction(radius=0.0)
    assert not road.covers(at(3.5, 5.5))


def test_a_road_going_on_into_another_way_has_no_notch():
    features = [
        way([(-50, 0), (0, 0)], highway="residential", width="6"),
        way([(0, 0), (0, 50)], highway="residential", width="6"),
    ]
    road = _surface_zones(
        BBOX, make_scene(*features),
        render_defaults=MeshSettings(sidewalks="off"),
    )["road"]
    # Outer side of the bend, 2 m from the shared node.
    assert road.covers(at(1.4, -1.4))


def test_dead_end_stays_round():
    features = [way([(-50, 0), (0, 0)], highway="residential", width="6")]
    road = _surface_zones(
        BBOX, make_scene(*features), render_defaults=MeshSettings(sidewalks="off"),
    )["road"]
    assert road.covers(at(2.5, 0))
    assert not road.covers(at(2.5, 2.5))


def test_export_reports_junctions():
    features = [
        way([(-50, 0), (0, 0), (50, 0)], highway="primary", width="10"),
        way([(0, 0), (0, 50)], highway="residential", width="6"),
    ]
    dem = [
        {"lon": ll(x, 0)[0], "lat": ll(0, y)[1], "elev": 10.0}
        for x in (-60, 0, 60) for y in (-60, 0, 60)
    ]
    _mesh, stats = build_full_mesh(
        BBOX, dem, make_scene(*features), include_buildings=False,
    )
    assert stats["road_junctions"] == {"junctions": 1, "corner_radius_m": 4.0}


def split(radius=0.0, **defaults):
    features = [
        # Two-lane link splitting into two one-lane links at (0, 0).
        way([(0, -60), (0, 0)], highway="trunk_link", lanes="2"),
        way([(0, 0), (-10, 40), (-30, 60)], highway="trunk_link", lanes="1"),
        way([(0, 0), (10, 40), (30, 60)], highway="trunk_link", lanes="1"),
    ]
    return _surface_zones(
        BBOX, make_scene(*features),
        render_defaults=MeshSettings(**{"junction_corner_radius_m": radius, "sidewalks": "off",
                         **defaults}),
    )["road"]


def test_a_carriageway_split_tapers_from_the_wider_way():
    """Livorno: a 6.4 m link split into two 3.2 m links in one step."""
    road = split()
    # Just past the split the branches still cover the 6.4 m width ...
    assert road.covers(at(-3.0, 1.0)) and road.covers(at(3.0, 1.0))
    # ... and narrow back to 3.2 m over 5 m per metre of change (16 m).
    branch = math.hypot(10, 40)
    ux, uy = -10 / branch, 40 / branch
    nx, ny = -uy, ux
    for s, half in ((8.0, 2.4), (20.0, 1.6)):
        assert road.covers(at(ux * s + nx * (half - 0.2), uy * s + ny * (half - 0.2)))
        assert not road.covers(at(ux * s + nx * (half + 0.3), uy * s + ny * (half + 0.3)))


def test_zero_taper_keeps_a_short_transition():
    road = split(road_width_taper_m_per_m=0.0)
    branch = math.hypot(10, 40)
    ux, uy = -10 / branch, 40 / branch
    nx, ny = -uy, ux
    # Only the 3 m minimum: at 8 m the branch is back to 1.6 m half width.
    assert not road.covers(at(ux * 8 + nx * 2.0, uy * 8 + ny * 2.0))


def test_a_side_road_at_a_junction_does_not_flare():
    road = t_junction(radius=0.0)
    # 6 m side road ending on a 10 m road: no flare to 10 m at its end.
    assert not road.covers(at(4.0, 6.0))


def test_a_wide_bridge_outline_narrows_to_the_road_leaving_it():
    """Livorno: a mapped deck far wider than its link ended in a step."""
    # 20 m wide, 120 m long deck carrying a 3.2 m link that goes on east.
    outline = Polygon([ll(-60, -10), ll(60, -10), ll(60, 10), ll(-60, 10)])
    link = way([(-60, 0), (60, 0)], highway="trunk_link", lanes="1")
    line = shape_of(link)
    trimmed, count = _taper_outline_exits(
        outline, [(line, 3.2)], {}, continues=lambda p: p.distance(at(60, 0)) < 1e-9,
    )
    assert count == 1
    # At the east edge the deck is the road's width ...
    assert trimmed.covers(at(59.5, 1.4)) and not trimmed.covers(at(59.5, 2.5))
    # ... widening at 5 m per metre to the outline's 20 m over 60 m at most.
    assert trimmed.covers(at(30, 4.0)) and not trimmed.covers(at(30, 6.0))
    assert trimmed.covers(at(-10, 9.5))
    # The west end, where nothing goes on, keeps the mapped outline.
    assert trimmed.covers(at(-59.5, 9.5))


def shape_of(feature):
    return shape(feature["geometry"])
