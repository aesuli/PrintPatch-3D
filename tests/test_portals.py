"""Tunnel and culvert portals (app/services/portals.py)."""

import numpy as np
import pytest

from app.services import portals
from app.services.mesh import build_full_mesh
from app.services.parts import PART_COLORS
from app.services.portals import empty_portal_report, find_mouths
from tests.helpers import Frame, part, make_scene
from app.render_profiles import MeshSettings

F = Frame(9.0, 45.0)
BBOX = F.square_bbox(60.0)


def _dem(height, half=60.0, step=6.0):
    return F.dem(height, -half, -half, half, half, step)


def hill(x, _y):
    """Flat to the west, rising 1:1 from x = 0 to 30 m."""
    return min(max(x, 0.0), 30.0)


def _road_into_hill(tunnel_tags=None, approach=None):
    tunnel = {"highway": "secondary", "tunnel": "yes", "layer": "-1"}
    tunnel.update(tunnel_tags or {})
    return [
        F.line(approach or [(-55, 0), (-2, 0)], {"highway": "secondary"}),
        F.line([(-2, 0), (50, 0)], tunnel),
    ]


def _build(features, dem_height=hill, defaults=None, **kwargs):
    return build_full_mesh(
        BBOX, _dem(dem_height), make_scene(*features),
        render_defaults=defaults, **{"include_buildings": False, **kwargs},
    )


def _inside(mesh, x, y, z) -> bool:
    """Point-in-solid by counting crossings of a vertical ray upward."""
    tri = mesh.vertices[mesh.faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
    w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
    w2 = 1.0 - w0 - w1
    hit = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    zs = w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2]
    crossings = np.unique(np.round(zs[hit & (zs > z)], 6))
    return len(crossings) % 2 == 1


def _scene_features(features):
    return make_scene(*features).features


def test_only_ends_meeting_a_drawn_surface_way_are_mouths():
    features = _scene_features([
        F.line([(-55, 0), (-2, 0)], {"highway": "secondary"}),
        F.line([(-2, 0), (30, 0)], {"highway": "secondary", "tunnel": "yes"}),
        F.line([(30, 0), (50, 0)], {"highway": "secondary", "tunnel": "yes"}),
        # A building passage joined to a street is not a tunnel mouth.
        F.line([(-60, -40), (-40, -40)], {"highway": "residential"}),
        F.line([(-40, -40), (-30, -40)], {"highway": "residential", "tunnel": "building_passage"}),
    ])
    report = empty_portal_report()

    mouths = find_mouths(features, BBOX, MeshSettings(), report=report)

    assert len(mouths) == 1
    assert mouths[0].point[0] == pytest.approx(-2.0, abs=0.01)
    assert mouths[0].inward[0] == pytest.approx(1.0)
    assert report["not_mouths"]["joint"] == 2
    assert report["not_mouths"]["dead_end"] == 1


def test_mouth_opening_follows_the_way_and_its_family():
    features = _scene_features([
        *_road_into_hill({"lanes": "2"}),
        F.line([(-55, 40), (-2, 40)], {"highway": "footway"}),
        F.line([(-2, 40), (50, 40)], {"highway": "footway", "tunnel": "yes"}),
    ])

    mouths = {m.kind: m for m in find_mouths(features, BBOX, MeshSettings(tunnel_side_clearance_m=0.5, lane_width_m=3.2))}

    assert mouths["road"].opening_m == pytest.approx(2 * 3.2 + 1.0)
    assert mouths["road"].clear_m == pytest.approx(4.5)
    assert mouths["pedestrian"].clear_m == pytest.approx(2.5)


def test_hillside_portal_has_a_headwall_and_a_hole_behind_the_opening():
    mesh, stats = _build(_road_into_hill())

    report = stats["tunnel_portals"]
    assert report["portals"]["road"] == 1
    assert stats["road_tunnel_portal_meshes"] == 1
    assert stats["feature_decisions"]["rendered_tunnel_portals"] == 1
    colours = {tuple(c) for c in mesh.visual.face_colors}
    assert tuple(PART_COLORS["structure"]) in colours
    terrain = part(mesh, "terrain")
    # Inside the opening, behind the headwall, there is no ground between
    # the road surface and the lintel; further in, the hill is solid.
    assert not _inside(terrain, 1.5, 0.0, 2.0)
    assert _inside(terrain, 12.0, 0.0, 2.0)


def test_coarse_hillside_is_backfilled_above_the_hole():
    def low_hill(x, _y):
        # Rises only to 4 m: more than half the portal, less than its top.
        return min(max(x, 0.0) * 0.5, 4.0)

    mesh, stats = _build(_road_into_hill(), dem_height=low_hill)

    report = stats["tunnel_portals"]
    assert report["portals"]["road"] == 1
    assert report["backfills"] == 1
    # Over the hole, between the lintel (4 m) and the portal top (5 m), the
    # natural ground is still below 2.5 m: the backfill roofs the hole.
    terrain = part(mesh, "terrain")
    assert _inside(terrain, 3.0, 0.0, 4.5)
    assert not _inside(terrain, 3.0, 0.0, 3.0)


def test_no_portal_on_flat_ground():
    _mesh, stats = _build(_road_into_hill(), dem_height=0.0)

    report = stats["tunnel_portals"]
    assert sum(report["portals"].values()) == 0
    assert report["omitted"] == {"flat_ground": 1}


def test_portal_too_small_to_print_is_dropped():
    _mesh, stats = _build(_road_into_hill(), defaults=MeshSettings(minimum_wall_m=12.0))

    assert stats["tunnel_portals"]["omitted"] == {"too_small": 1}
    assert stats["tunnel_portal_meshes"] == 0


def test_portal_frame_members_are_never_thinner_than_the_minimum_wall():
    _mesh, stats = _build(_road_into_hill(), defaults=MeshSettings(minimum_wall_m=3.0, tunnel_side_frame_m=1.0, tunnel_headwall_thickness_m=1.0))
    assert stats["tunnel_portals"]["portals"]["road"] == 1

    features = _scene_features(_road_into_hill())
    mouths = find_mouths(features, BBOX, MeshSettings())
    built = portals.build_portals(
        mouths, BBOX, _dem(hill), 0.0, 1.0,
        MeshSettings(minimum_wall_m=3.0, tunnel_side_frame_m=1.0, tunnel_headwall_thickness_m=1.0),
    )
    headwall = built.headwalls[0]
    # Thickness along the tunnel is the minimum wall, not the 1 m setting.
    assert headwall.bounds[1][0] - headwall.bounds[0][0] == pytest.approx(3.0, abs=0.05)


def test_hole_running_into_a_building_drops_the_portal():
    ring = [F.ll(x, y) for x, y in ((0, -8), (12, -8), (12, 8), (0, 8), (0, -8))]
    building = {"type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"tags": {"building": "yes", "height": "10"}}}

    _mesh, stats = _build([*_road_into_hill(), building], include_buildings=True)

    assert stats["tunnel_portals"]["omitted"].get("building") == 1


def test_culvert_gets_a_headwall_across_the_channel_at_each_mouth():
    features = [
        F.line([(-55, 0), (55, 0)], {"highway": "residential"}),
        F.line([(0, -55), (0, -6)], {"waterway": "river", "width": "8"}),
        F.line([(0, -6), (0, 6)], {"waterway": "river", "width": "8", "tunnel": "culvert"}),
        F.line([(0, 6), (0, 55)], {"waterway": "river", "width": "8"}),
    ]
    mesh, stats = _build(features, dem_height=0.0)

    report = stats["tunnel_portals"]
    assert report["portals"]["culvert"] == 2
    assert stats["culvert_portal_meshes"] == 2
    structure = mesh.submesh([[
        i for i, c in enumerate(mesh.visual.face_colors)
        if tuple(c) == tuple(PART_COLORS["structure"])
    ]], append=True, repair=False)
    # Each headwall spans the 8 m channel plus its piers, across the stream.
    assert structure.bounds[1][0] - structure.bounds[0][0] >= 8.0
    assert np.all(np.abs(structure.bounds[:, 1]) >= 5.0)


def test_parallel_bores_share_one_headwall():
    features = [
        F.line([(-55, -3), (-2, -3)], {"railway": "rail"}),
        F.line([(-2, -3), (50, -3)], {"railway": "rail", "tunnel": "yes"}),
        F.line([(-55, 3), (-2, 3)], {"railway": "rail"}),
        F.line([(-2, 3), (50, 3)], {"railway": "rail", "tunnel": "yes"}),
    ]
    _mesh, stats = _build(features)

    report = stats["tunnel_portals"]
    assert report["mouths"] == 2
    assert report["portals"]["railway"] == 1
    assert report["merged_mouths"] == 1


@pytest.mark.parametrize("setting,tags", [
    ("tunnel_road_portals", {"highway": "secondary"}),
    ("tunnel_pedestrian_portals", {"highway": "footway"}),
    ("tunnel_railway_portals", {"railway": "rail"}),
])
def test_portal_families_can_be_disabled(setting, tags):
    features = [
        F.line([(-55, 0), (-2, 0)], tags),
        F.line([(-2, 0), (50, 0)], {**tags, "tunnel": "yes"}),
    ]
    _mesh, stats = _build(features, defaults=MeshSettings(**{setting: False}))

    assert stats["tunnel_portals"]["mouths"] == 0
