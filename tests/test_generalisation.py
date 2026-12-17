"""Print-scale generalisation (G): features narrower than the minimum wall."""
import pytest
from shapely.geometry import shape

from app import main
from app.render_profiles import RenderProfile
from app.services.decision_summary import build_decision_summary
from app.services.mesh import build_full_mesh
from tests.helpers import Frame, make_scene, part

MM_PER_M = 0.2  # 1:5000; the default 0.8 mm minimum wall is 4 m


def _profile(**generalisation):
    return RenderProfile(generalisation=generalisation)


def _resolved(scene, profile):
    return main._scene_for_profile(scene, profile, MM_PER_M)


def _flat(frame, half=60.0):
    return frame.square_bbox(half), frame.dem(10.0, -half, -half, half, half, 20)


def _report(feature):
    report = feature.decision_report()
    return report["status"], [item["reason"] for item in report["decisions"]]


@pytest.mark.parametrize("policy, status, reason", [
    ("literal", "rendered", "printed_below_minimum_wall"),
    ("exaggerate", "generalised", "widened_to_minimum_wall"),
    ("omit", "omitted", "below_minimum_wall"),
])
def test_a_thin_footway_follows_the_roads_policy(policy, status, reason):
    frame = Frame(10.0, 45.0)
    footway = frame.line([(-50, 0), (50, 0)], highway="footway")  # 2 m wide
    street = frame.line([(-50, 30), (50, 30)], highway="primary")  # wider than 4 m

    thin, wide = _resolved(make_scene(footway, street), _profile(roads=policy)).features

    assert _report(thin)[0] == status and reason in _report(thin)[1]
    assert _report(wide)[0] == "rendered"
    # The measurement keeps the mapped width.
    [width] = [m.value for m in thin.measurements if m.name == "surface_width"]
    assert width == pytest.approx(2.0)


@pytest.mark.parametrize("policy, printed_mm", [("literal", 0.4), ("exaggerate", 0.8)])
def test_widening_prints_the_footway_at_the_minimum_wall(policy, printed_mm):
    frame = Frame(10.0, 45.0)
    bbox, dem = _flat(frame)
    profile = _profile(roads=policy)
    scene = _resolved(make_scene(frame.line([(-50, 0), (50, 0)], highway="footway")), profile)

    mesh, _stats = build_full_mesh(bbox, dem, scene, scale=MM_PER_M, include_buildings=False,
                                   render_defaults=profile.mesh_settings(MM_PER_M))

    path = part(mesh, "sidewalk")  # footways print as walking surfaces
    assert path.bounds[1][1] - path.bounds[0][1] == pytest.approx(printed_mm, abs=0.02)


def test_omitted_footways_are_not_built():
    frame = Frame(10.0, 45.0)
    bbox, dem = _flat(frame)
    profile = _profile(roads="omit")
    scene = _resolved(make_scene(frame.line([(-50, 0), (50, 0)], highway="footway")), profile)

    mesh, _stats = build_full_mesh(bbox, dem, scene, scale=MM_PER_M, include_buildings=False,
                                   render_defaults=profile.mesh_settings(MM_PER_M))

    assert part(mesh, "sidewalk").is_empty


@pytest.mark.parametrize("policy, pieces", [("literal", 2), ("exaggerate", 1)])
def test_widened_features_close_the_thin_strip_between_them(policy, pieces):
    frame = Frame(10.0, 45.0)
    bbox, dem = _flat(frame)
    profile = _profile(roads=policy)
    # 5 m apart: widened to 4 m, they leave a 1 m strip, closed into one insert.
    paths = [frame.line([(-50, y), (50, y)], highway="footway") for y in (0.0, 5.0)]
    scene = _resolved(make_scene(*paths), profile)

    mesh, stats = build_full_mesh(bbox, dem, scene, scale=MM_PER_M, include_buildings=False,
                                  render_defaults=profile.mesh_settings(MM_PER_M))

    assert len(part(mesh, "sidewalk").split(only_watertight=False)) == pieces
    merged = stats["generalisation_merged_m2"].get("roads", 0.0)
    assert (merged > 90.0) == (policy == "exaggerate")  # about 1 m × 100 m


def test_thin_areas_are_trimmed_or_dropped():
    frame = Frame(10.0, 45.0)
    # A 20 m pond with a 1.5 m wide, 30 m long inlet, and a 2 m wide ditch pond.
    pond = frame.area([frame.ll(x, y) for x, y in (
        (0, 0), (20, 0), (20, 9), (50, 9), (50, 10.5), (20, 10.5), (20, 20), (0, 20), (0, 0))],
        natural="water")
    sliver = frame.area((0, 40, 40, 42), natural="water")

    trimmed, dropped = _resolved(make_scene(pond, sliver), _profile()).features
    kept, _ = _resolved(make_scene(pond, sliver), _profile(areas="literal")).features

    assert _report(trimmed) == ("generalised", ["profile_enabled", "trimmed_to_minimum_wall"])
    assert _report(dropped)[0] == "omitted" and "below_minimum_wall" in _report(dropped)[1]
    area = lambda feature: shape(feature.geometry).area
    assert area(trimmed) < area(kept)
    assert shape(trimmed.geometry).bounds[2] < frame.ll(25, 0)[0]


def test_summary_counts_thin_and_generalised_features():
    frame = Frame(10.0, 45.0)
    paths = [frame.line([(-50, y), (50, y)], highway="footway") for y in (0.0, 20.0)]
    rail = frame.line([(-50, 40), (50, 40)], railway="rail")
    profile = _profile(railways="exaggerate")
    scene = _resolved(make_scene(*paths, rail), profile)

    summary = build_decision_summary(scene, profile, mm_per_m=MM_PER_M)

    assert summary["generalisation"] == {
        "generalised": {"widened_to_minimum_wall": 1}, "printed_below_minimum_wall": 2}
    codes = {warning["code"] for warning in summary["warnings"]}
    assert {"printed_below_minimum_wall", "generalised_features"} <= codes
