"""Landmarks (C): towers, tanks and monuments as buildings, point towers as pins,
city walls mapped only as historic."""
import pytest
from shapely.geometry import shape

from app import main
from app.render_profiles import RenderProfile
from app.services.height import estimate_height
from app.services.mesh import build_full_mesh
from app.services.osm import OSMSource
from app.services.scene import semantic_rule
from tests.helpers import Frame, make_scene, part

MM_PER_M = 0.2  # 1:5000; the default 0.8 mm minimum wall is 4 m


@pytest.mark.parametrize("tags, scene_type", [
    ({"man_made": "tower", "tower:type": "bell_tower"}, "Building"),
    ({"man_made": "storage_tank"}, "Building"),
    ({"historic": "monument"}, "Building"),
    ({"man_made": "mast"}, "LandmarkStructure"),
    ({"historic": "citywalls"}, "Barrier"),
])
def test_landmarks_are_classified(tags, scene_type):
    assert semantic_rule(tags).scene_type == scene_type


@pytest.mark.parametrize("tags, height, source", [
    ({"man_made": "chimney"}, 40.0, "landmark_default"),
    ({"building": "yes", "man_made": "storage_tank"}, 12.0, "landmark_default"),
    ({"building": "roof"}, 4.5, "typology_default"),
    ({"man_made": "tower", "height": "31"}, 31.0, "height"),
])
def test_landmark_heights(tags, height, source):
    defaults = RenderProfile().mesh_settings()
    assert estimate_height(tags, defaults) == (height, source)


def test_landmark_heights_follow_the_profile():
    defaults = RenderProfile(buildings={"landmark_heights_m": {"chimney": 55}}).mesh_settings()
    assert estimate_height({"man_made": "chimney"}, defaults) == (55.0, "landmark_default")


def test_only_point_towers_and_chimneys_survive_extraction():
    out = OSMSource._normalise_elements([
        {"type": "node", "id": 1, "lon": 9.0, "lat": 39.0, "tags": {"man_made": "chimney"}},
        {"type": "node", "id": 2, "lon": 9.0, "lat": 39.0, "tags": {"man_made": "mast"}},
        {"type": "node", "id": 3, "lon": 9.0, "lat": 39.0, "tags": {"historic": "memorial"}},
    ])
    assert [(f["properties"]["osm_id"], f["geometry"]["type"]) for f in out] == [(1, "Point")]


@pytest.mark.parametrize("diameter, side_m", [(None, 4.0), ("6", 6.0)])
def test_a_point_chimney_prints_as_a_pin(diameter, side_m):
    frame = Frame(10.0, 45.0)
    tags = {"man_made": "chimney"} | ({"diameter": diameter} if diameter else {})
    profile = RenderProfile()
    scene = main._scene_for_profile(make_scene(frame.point(0, 0, **tags)), profile, MM_PER_M)

    [pin] = scene.features
    report = pin.decision_report()
    assert report["status"] == "generalised"
    assert "point_as_pin" in [item["reason"] for item in report["decisions"]]
    assert shape(pin.geometry).area == pytest.approx(side_m ** 2 / (frame.m_per_deg_lon * frame.m_per_deg_lat),
                                                     rel=0.01)

    bbox, dem = frame.square_bbox(60.0), frame.dem(10.0, -60, -60, 60, 60, 20)
    mesh, _stats = build_full_mesh(bbox, dem, scene, scale=MM_PER_M,
                                   render_defaults=profile.mesh_settings(MM_PER_M))
    building = part(mesh, "building")
    (x0, y0, _z0), (x1, y1, z1) = building.bounds
    assert x1 - x0 == pytest.approx(side_m * MM_PER_M, abs=0.02)
    assert y1 - y0 == pytest.approx(side_m * MM_PER_M, abs=0.02)
    assert z1 - mesh.bounds[0][2] > 40.0 * MM_PER_M  # stands 40 m above the ground


def test_a_city_wall_mapped_only_as_historic_is_drawn():
    frame = Frame(10.0, 45.0)
    bbox, dem = frame.square_bbox(60.0), frame.dem(10.0, -60, -60, 60, 60, 20)
    wall = frame.line([(-40, 0), (40, 0)], historic="citywalls")
    profile = RenderProfile()
    scene = main._scene_for_profile(make_scene(wall), profile, MM_PER_M)

    mesh, _stats = build_full_mesh(bbox, dem, scene, scale=MM_PER_M,
                                   render_defaults=profile.mesh_settings(MM_PER_M))

    assert not part(mesh, "wall").is_empty
