"""Network profile: one height per node, grade-limited ramps, taut decks."""
import dataclasses

import numpy as np
import pytest

from app.render_profiles import MeshSettings
from app.services.geo import lonlat_to_m
from app.services.mesh import build_full_mesh
from app.services.parts import PART_COLORS
from app.services.transport_profile import build_transport_profile
from tests.helpers import Frame, make_scene

F = Frame(12.5, 41.9)
ll, way = F.ll, F.line
BBOX = F.square_bbox(200.0)


def flat_dem():
    return F.dem(10.0, -200, -200, 200, 200, 20.0)

DEFAULTS = MeshSettings(road_recess_m=0.5, bridge_deck_thickness_m=0.4)


def solve(features, **kwargs):
    built = make_scene(*features)
    profile = build_transport_profile(
        built.features, BBOX, flat_dem(), dataclasses.replace(DEFAULTS, **kwargs)
    )
    return built, profile


def test_bridge_ends_meet_their_roads_and_ramps_keep_to_the_grade():
    features = [
        way([(-150, 0), (-20, 0)], highway="primary"),
        way([(-20, 0), (20, 0)], highway="primary", bridge="yes", layer="1"),
        way([(20, 0), (150, 0)], highway="primary"),
        way([(0, -100), (0, 100)], highway="residential"),
    ]
    scene, profile = solve(features)
    west, bridge, east, _below = (f.scene_id for f in scene.features)

    # One height at each shared node, whichever way asks.
    for x in (-20, 20):
        assert profile.top_on_way(bridge, *ll(x, 0)) == pytest.approx(
            profile.top_on_way(west if x < 0 else east, *ll(x, 0)), abs=1e-9
        )
    # 4.5 m clearance over the road below, under a 0.4 m deck.
    assert profile.top_on_way(bridge, *ll(0, 0)) == pytest.approx(14.9)
    # A 40 m bridge cannot climb 5.4 m at 8 %: the approaches ramp up.
    assert profile.raise_at("road", *ll(-30, 0)) > 0.5
    assert profile.raise_at("road", *ll(-120, 0)) == 0.0
    assert profile.stats["max_grade_pct"] <= 8.0 + 1e-6
    assert profile.stats["raised_approach_length_m"] > 0


def test_a_footbridge_at_a_bridge_end_does_not_lift_the_road():
    """Via Po, Cagliari: a footbridge sharing the end node made a 5.6 m step."""
    features = [
        way([(-150, 0), (-20, 0)], highway="primary"),
        way([(-20, 0), (60, 0)], highway="primary", bridge="yes", layer="1"),
        way([(60, 0), (150, 0)], highway="primary"),
        way([(20, -100), (20, 100)], highway="residential"),
        way([(-20, 0), (-20, 60)], highway="footway", bridge="yes", layer="1"),
    ]
    scene, profile = solve(features)
    west, bridge = scene.features[0].scene_id, scene.features[1].scene_id

    end = profile.top_on_way(bridge, *ll(-20, 0))
    assert end == pytest.approx(profile.top_on_way(west, *ll(-20, 0)))
    # Within ramp reach of the 14.9 m crossing (40 m away), not lifted to it.
    assert end == pytest.approx(14.9 - 0.08 * 40.0, abs=0.05)
    assert profile.stats["max_grade_pct"] <= 8.0 + 1e-6


def test_layer_alone_never_lifts_a_way():
    features = [
        way([(-150, 0), (150, 0)], highway="service", layer="3"),
        way([(0, -150), (0, 150)], highway="primary"),
    ]
    _scene, profile = solve(features)
    assert profile.anchors == []
    assert profile.raise_at("road", *ll(0, 0)) == 0.0


def test_upper_bridge_clears_the_lower_bridge_deck():
    features = [
        way([(-150, 0), (-60, 0)], highway="primary"),
        way([(-60, 0), (60, 0)], highway="primary", bridge="yes", layer="1"),
        way([(60, 0), (150, 0)], highway="primary"),
        way([(0, -100), (0, 100)], highway="residential"),
        way([(-150, 30), (-100, 30)], highway="trunk"),
        way([(-100, 30), (20, -30), (100, -30)], highway="trunk",
            bridge="yes", layer="2"),
        way([(100, -30), (150, -30)], highway="trunk"),
    ]
    scene, profile = solve(features)
    lower, upper = scene.features[1].scene_id, scene.features[5].scene_id
    crossing = [a for a in profile.anchors if a["source"] == "road"
                and a["required_m"] == pytest.approx(4.5)]
    assert crossing and all(a["achieved_m"] >= 4.5 - 1e-6 for a in crossing)
    lower_tops = [profile.top_on_way(lower, *ll(x, 0)) for x in range(-50, 51, 5)]
    assert max(lower_tops) <= 14.9 + 1e-6
    # The upper deck sits a clearance and a deck above the lower top.
    x_cross = -100 + 120 * (30 / 60)  # where y = 0 on the upper way
    top_upper = profile.top_on_way(upper, *ll(x_cross, 0))
    top_lower = profile.top_on_way(lower, *ll(x_cross, 0))
    assert top_upper >= top_lower + 4.5 + 0.4 - 1e-6


def test_a_bridge_cut_by_the_patch_edge_runs_level_to_the_edge():
    features = [
        way([(-150, 0), (-40, 0)], highway="primary"),
        way([(-40, 0), (300, 0)], highway="primary", bridge="yes", layer="1"),
        way([(0, -150), (0, 150)], highway="residential"),
    ]
    scene, profile = solve(features)
    bridge = scene.features[1].scene_id
    # Taut from the crossing to the free cut end: level, not landing.
    assert profile.top_on_way(bridge, *ll(199, 0)) == pytest.approx(14.9)


def test_export_reports_the_profile():
    features = [
        way([(-150, 0), (-20, 0)], highway="primary"),
        way([(-20, 0), (20, 0)], highway="primary", bridge="yes", layer="1"),
        way([(20, 0), (150, 0)], highway="primary"),
        way([(0, -100), (0, 100)], highway="residential"),
    ]
    mesh, stats = build_full_mesh(
        BBOX, flat_dem(), make_scene(*features), include_buildings=False,
        render_defaults=DEFAULTS,
    )
    report = stats["transport_profile"]
    assert report["bridge_ways"] == 1
    assert report["max_grade_pct"] <= 8.0 + 1e-6
    assert report["max_approach_raise_m"] > 0.5
    assert stats["bridge_clearance_validation"]["violations"] == 0
    assert mesh.is_watertight


def _top_at(mesh, faces, x, y):
    """Highest z of the given faces over (x, y), or None."""
    tri = mesh.vertices[mesh.faces[faces]]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-12
    l1 = np.where(ok, ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / np.where(ok, den, 1), -1)
    l2 = np.where(ok, ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / np.where(ok, den, 1), -1)
    l3 = 1 - l1 - l2
    inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
    if not inside.any():
        return None
    z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
    return float(z[inside].max())


def test_raised_approach_tops_follow_the_ramp_across_the_road():
    """Livorno: tops interpolated over a few outline vertices folded."""
    features = [
        way([(-150, 0), (-20, 0)], highway="primary"),
        way([(-20, 0), (20, 0)], highway="primary", bridge="yes", layer="1"),
        way([(20, 0), (150, 0)], highway="primary"),
        way([(0, -100), (0, 100)], highway="residential"),
    ]
    built, profile = solve(features)
    mesh, _stats = build_full_mesh(
        BBOX, flat_dem(), built, include_buildings=False,
        render_defaults=DEFAULTS,
    )
    origin = ((BBOX.west + BBOX.east) / 2, (BBOX.south + BBOX.north) / 2)
    up = [i for i, n in enumerate(mesh.face_normals) if n[2] > 0.5]
    road = [
        i for i in up
        if tuple(mesh.visual.face_colors[i][:3]) == tuple(PART_COLORS["road"][:3])
    ]
    far = _top_at(mesh, road, *lonlat_to_m(*ll(-130, 0), origin))
    for x in (-70, -55, -40, -30):
        for y in (-2.3, 0.3, 2.3):
            top = _top_at(mesh, road, *lonlat_to_m(*ll(x, y), origin))
            expected = profile.raise_at("road", *ll(x, 0))
            assert top - far == pytest.approx(expected, abs=0.15)
