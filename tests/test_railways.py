"""Railways: track beds, rails, trams and platforms."""
import pytest

from app.services.features import _railway_width_m
from app.services.mesh import build_full_mesh
from app.services.surfaces import _surface_zones
from app.services.scene import Scene
from tests.helpers import london_bbox, london_dem, make_scene
from app.render_profiles import MeshSettings


def test_surface_railway_uses_gauge_and_can_be_disabled():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": {"railway": "rail", "gauge": "1435"}}}
    zones = _surface_zones(london_bbox(), make_scene(feature))

    assert zones["railway"] is not None
    assert _railway_width_m(feature["properties"]["tags"]) == pytest.approx(3.035)
    assert (
        _surface_zones(
            london_bbox(), make_scene(feature), include_railways=False
        )["railway"]
        is None
    )


@pytest.mark.parametrize(
    "extra_tags",
    [
        {"bridge": "yes"},
        {"tunnel": "yes"},
        {"railway": "disused"},
        {"railway": "subway"},
    ],
)
def test_non_surface_or_inactive_railway_is_not_stamped(extra_tags):
    tags = {"railway": "rail", **extra_tags}
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": tags}}

    assert _surface_zones(london_bbox(), make_scene(feature))["railway"] is None


@pytest.mark.parametrize("layer", ["1", "-1"])
def test_layer_alone_does_not_lift_a_railway_off_the_surface(layer):
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": {"railway": "tram", "layer": layer}}}

    assert _surface_zones(london_bbox(), make_scene(feature))["railway"] is not None


def test_surface_railway_is_fused_into_printable_terrain():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": {"railway": "rail"}}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )

    assert stats["railway_meshes"] == 1
    assert (87, 74, 66, 255) in {
        tuple(color) for color in mesh.visual.face_colors
    }
    assert mesh.is_watertight

    _mesh, disabled = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False, include_railways=False,
    )
    assert disabled["railway_meshes"] == 0
    assert (
        disabled["feature_decisions"]["omitted"]["railways_disabled"] == 1
    )


def test_surface_railway_adds_two_printable_rail_indications():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.5008], [-0.12742, 51.5008],
    ]}, "properties": {"tags": {"railway": "rail", "gauge": "1000"}}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )

    assert mesh.is_watertight
    assert stats["rail_indication_meshes"] == 2
    assert stats["feature_decisions"]["rendered_rail_indications"] == 2


def test_rail_indications_can_be_disabled_and_stay_off_embedded_trams():
    rail = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50078], [-0.12742, 51.50078],
    ]}, "properties": {"tags": {"railway": "rail"}}}
    tram = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50082], [-0.12742, 51.50082],
    ]}, "properties": {"tags": {"railway": "tram"}}}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(rail, tram),
        include_buildings=False,
        render_defaults=MeshSettings(railway_rail_indications=False),
    )
    assert stats["rail_indication_meshes"] == 0

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(tram),
        include_buildings=False,
    )
    assert stats["rail_indication_meshes"] == 0


def test_embedded_tram_reuses_road_surface_instead_of_cutting_a_track_bed():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential", "width": "8"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"railway": "tram"}}},
    ]}

    zones = _surface_zones(london_bbox(), Scene.from_geojson(features))

    assert zones["road"] is not None
    assert zones["embedded_tram"] is not None
    assert zones["railway"] is None


def test_area_and_linear_rail_platforms_become_raised_watertight_solids():
    features = {"features": [
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12758, 51.50074], [-0.12753, 51.50074],
            [-0.12753, 51.50079], [-0.12758, 51.50079],
            [-0.12758, 51.50074],
        ]]}, "properties": {"tags": {"railway": "platform", "height": "0.7"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12748, 51.50082], [-0.12742, 51.50082],
        ]}, "properties": {"tags": {"public_transport": "platform", "width": "2"}}},
    ]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        include_buildings=False, include_roads=False, include_water=False,
    )

    assert mesh.is_watertight
    assert stats["rail_platform_meshes"] == 2
    assert stats["feature_decisions"]["source_rail_platforms"] == 2
    assert stats["feature_decisions"]["rendered_rail_platforms"] == 2


@pytest.mark.parametrize("extra_tags", [
    {"location": "underground", "layer": "-2"},
    {"tunnel": "yes"},
])
def test_underground_platforms_are_omitted(extra_tags):
    # New York: metro platforms printed on the surface over Central Park South.
    feature = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12758, 51.50074], [-0.12753, 51.50074],
        [-0.12753, 51.50079], [-0.12758, 51.50079],
        [-0.12758, 51.50074],
    ]]}, "properties": {"tags": {
        "railway": "platform", "public_transport": "platform", **extra_tags}}}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False, include_roads=False, include_water=False,
    )

    decisions = stats["feature_decisions"]
    assert stats["rail_platform_meshes"] == 0
    assert decisions["omitted"]["rail_platform_underground"] == 1
    [report] = [r for r in decisions["per_feature"] if r["scene_type"] == "RailPlatform"]
    assert report["status"] == "omitted"
