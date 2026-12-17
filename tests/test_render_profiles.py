"""Rendering-profile (schema v2) validation and mesher-input tests."""
import pytest
from pydantic import ValidationError

from app.render_profiles import (
    DEFAULT_LANDCOVER_MATERIALS,
    list_builtin_profiles,
    PROFILE_SCHEMA_VERSION,
    RenderProfile,
    resolve_profile,
)
from app.services.dem import exaggerate_dem, flat_grid
from app.services.geo import BBoxMetrics
from app.services.height import estimate_height
from app.services.features import _railway_width_m, _wall_height_m, _wall_width_m, _water_structure_height_m, _water_structure_width_m
from app.services.surfaces import _surface_zones
from app.services.scene import Scene
from app.services.transport_profile import build_transport_profile
from tests.helpers import make_scene


def test_balanced_profile_matches_existing_export_defaults():
    profile = resolve_profile(None)

    assert profile.name == "Default"
    assert profile.layers.terrain is True
    assert profile.layers.buildings is True
    assert profile.base.insert_depth_mode == "fixed"
    assert profile.base.insert_depth_mm == 1.0
    assert profile.base.thickness_mm == 3.0
    assert profile.relief.vertical_exaggeration == 1.0
    assert profile.transport.road_categories["raceway"] is True
    assert profile.tunnels.road_portals is True
    assert profile.tunnels.railway_portals is True
    assert profile.tunnels.culvert_portals is True
    assert profile.tunnels.pedestrian_portals is True
    assert profile.tunnels.backfill is True
    assert profile.tunnels.cover_search_m == 40.0


def test_assembly_gaps_default_to_bounded_directional_values():
    output = RenderProfile().output
    assert output.assembly_horizontal_gap_mm == 0.15
    assert output.assembly_vertical_gap_mm == 0.05
    for invalid in (-0.1, 2.5):
        with pytest.raises(ValidationError):
            RenderProfile(output={"assembly_horizontal_gap_mm": invalid})
        with pytest.raises(ValidationError):
            RenderProfile(output={"assembly_vertical_gap_mm": invalid})


def test_the_assembly_gap_is_off_by_default_and_zeroes_the_mesh_default():
    assert RenderProfile().output.assembly_gap_enabled is False
    profile = RenderProfile()
    assert profile.mesh_settings().assembly_horizontal_gap_mm == 0.0
    assert profile.mesh_settings().assembly_vertical_gap_mm == 0.0


def test_sea_datum_controls_default_to_zero_and_are_bounded():
    defaults = RenderProfile().mesh_settings()
    assert defaults.sea_level_offset_m == 0.0
    assert defaults.coast_adjust_distance_m == 100.0
    assert defaults.coast_bank_blend_distance_m == 50.0
    assert RenderProfile(terrain={"sea_level_offset_m": 1.5}).mesh_settings().sea_level_offset_m == 1.5
    for invalid in (
        {"sea_level_offset_m": 501}, {"coast_adjust_distance_m": -1},
        {"coast_bank_blend_distance_m": -1},
    ):
        with pytest.raises(ValidationError):
            RenderProfile(terrain=invalid)


def test_tunnel_portal_families_can_be_disabled_independently():
    profile = RenderProfile(tunnels={
        "road_portals": False,
        "pedestrian_portals": False,
        "railway_portals": True,
        "culvert_portals": False,
    })

    defaults = profile.mesh_settings()
    assert defaults.tunnel_road_portals is False
    assert defaults.tunnel_railway_portals is True
    assert defaults.tunnel_culvert_portals is False
    assert defaults.tunnel_pedestrian_portals is False
    assert defaults.tunnel_backfill is True
    assert defaults.tunnel_cover_search_m == pytest.approx(40.0)


def test_road_categories_can_be_disabled_independently():
    profile = RenderProfile(transport={"road_categories": {"raceway": False}})

    assert profile.transport.road_categories["raceway"] is False
    assert profile.transport.road_categories["major"] is True


def test_aeroway_categories_can_be_disabled_independently():
    profile = RenderProfile(transport={"aeroway_categories": {"taxiway": False}})

    assert profile.transport.aeroway_categories["taxiway"] is False
    assert profile.transport.aeroway_categories["runway"] is True


def test_flat_terrain_profile_needs_no_elevation_source():
    profile = RenderProfile(terrain={"elevation_mode": "flat"})
    bbox = BBoxMetrics.from_bbox(10.0, 45.0, 10.01, 45.01, "high")

    points = flat_grid(bbox)

    assert profile.terrain.elevation_mode == "flat"
    assert points and {point["elev"] for point in points} == {0.0}


def test_profile_defaults_change_surface_widths_used_by_the_mesher():
    bbox = BBoxMetrics.from_bbox(10.0, 45.0, 10.01, 45.01, "high")
    features = {"features": [{
        "type": "Feature",
        "properties": {"tags": {"highway": "residential"}},
        "geometry": {"type": "LineString", "coordinates": [
            [10.001, 45.005], [10.009, 45.005],
        ]},
    }]}
    default_road = _surface_zones(bbox, Scene.from_geojson(features))["road"]
    profile = RenderProfile(transport={"road_widths_m": {"residential": 16}})
    profile_road = _surface_zones(
        bbox, Scene.from_geojson(features), render_defaults=profile.mesh_settings()
    )["road"]

    assert profile_road.area > default_road.area * 2


def test_profile_wall_dimensions_are_consumed_by_wall_helpers():
    profile = RenderProfile(
        barriers={"wall_heights_m": {"wall": 3}, "wall_widths_m": {"wall": 0.9}}
    )

    defaults = profile.mesh_settings()
    assert _wall_height_m({"barrier": "wall"}, defaults) == 3
    assert _wall_width_m({"barrier": "wall"}, defaults) == 0.9


def test_profile_building_fallbacks_are_consumed_by_height_estimation():
    profile = RenderProfile(
        buildings={
            "default_building_height_m": 9,
            "house_floor_height_m": 4,
            "typology_heights_m": {"apartments": 20},
        }
    )
    defaults = profile.mesh_settings()

    assert estimate_height({}, defaults) == (9, "default")
    assert estimate_height({"building": "house", "building:levels": "2"}, defaults) == (8, "building:levels")
    assert estimate_height({"building": "apartments"}, defaults) == (20, "typology_default")


def test_profile_bridge_clearance_is_consumed_by_the_network_profile():
    bbox = BBoxMetrics.from_bbox(-0.1276, 51.5007, -0.1274, 51.5009)
    scene = make_scene(
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008]]},
         "properties": {"tags": {"highway": "residential", "bridge": "yes"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089]]},
         "properties": {"tags": {"highway": "primary"}}},
    )
    dem = [
        {"lon": lon, "lat": lat, "elev": 10.0}
        for lon in (-0.1276, -0.1274) for lat in (51.5007, 51.5009)
    ]
    profile = RenderProfile(bridges={"clearance_m": {
        "road": 9, "railway": 6, "water": 2, "default": 1,
    }})

    solved = build_transport_profile(
        scene.features, bbox, dem, profile.mesh_settings(1.0)
    )
    assert [(a["source"], a["required_m"]) for a in solved.anchors] == [("road", 9.0)]
    assert solved.anchors[0]["achieved_m"] == pytest.approx(9.0)
    assert profile.mesh_settings().bridge_abutments is True
    assert profile.mesh_settings().bridge_abutment_depth_m == pytest.approx(2.0)
    assert profile.mesh_settings().bridge_mapped_supports is True
    assert profile.mesh_settings().bridge_support_diameter_m == pytest.approx(1.0)


def test_profile_railway_widths_are_consumed_by_track_bed_logic():
    profile = RenderProfile(transport={
        "railway_default_width_m": 5,
        "tram_default_width_m": 4,
        "railway_gauge_side_allowance_m": 2,
        "railway_minimum_gauge_width_m": 3,
    })
    defaults = profile.mesh_settings()

    assert _railway_width_m({"railway": "rail"}, defaults) == 5
    assert _railway_width_m({"railway": "tram"}, defaults) == 4
    assert _railway_width_m({"railway": "rail", "gauge": "1000"}, defaults) == 3
    assert defaults.railway_rail_indications is True
    # Printed 0.4 × 0.2 mm at the default 1 mm per metre.
    assert defaults.railway_rail_width_m == pytest.approx(0.4)
    assert defaults.railway_rail_relief_m == pytest.approx(0.2)


def test_profile_water_structure_dimensions_are_consumed_by_helpers():
    profile = RenderProfile(structures={
        "water_structure_widths_m": {"pier": 8},
        "default_water_structure_height_m": 2.5,
    })
    defaults = profile.mesh_settings()

    assert _water_structure_width_m({"man_made": "pier"}, defaults) == 8
    assert _water_structure_height_m({"man_made": "pier"}, defaults) == 2.5


@pytest.mark.parametrize("document", [
    {"schema_version": 1},
    {"schema_version": 3},
    {"printer": {"minimum_wall_mm": 0}},
    {"printability": {"minimum_wall_mm": 0.8}},
    {"output": {"assembly_mode": "run arbitrary code"}},
    {"arbitrary_overpass_query": "nwr[building]"},
])
def test_profile_rejects_unsupported_or_unsafe_data(document):
    with pytest.raises(ValidationError):
        RenderProfile.model_validate(document)


def test_builtin_catalogue_is_valid_distinct_and_led_by_default():
    catalogue = list_builtin_profiles()

    assert [item["id"] for item in catalogue] == [
        "default", "terrain_only", "topographic_relief",
        "hydrology_and_coast", "racetrack", "map", "resin",
    ]
    assert len({item["name"] for item in catalogue}) == len(catalogue)
    for item in catalogue:
        assert RenderProfile.model_validate(item["profile"]).name == item["name"]
        assert item["description"]

    default = {**catalogue[0]["profile"], "description": ""}
    assert default == RenderProfile().model_dump(mode="json")


def test_builtin_catalogue_returns_independent_copies():
    list_builtin_profiles()[0]["profile"]["layers"]["terrain"] = False

    assert list_builtin_profiles()[0]["profile"]["layers"]["terrain"] is True


def test_builtins_resolve_layers_and_water_consistently():
    profiles = {item["id"]: RenderProfile.model_validate(item["profile"])
                for item in list_builtin_profiles()}

    terrain_only = resolve_profile(profiles["terrain_only"])
    assert [name for name, on in terrain_only.layers.model_dump().items() if on] == ["terrain"]
    assert not any(terrain_only.transport.road_categories.values())

    relief = resolve_profile(profiles["topographic_relief"])
    assert (relief.layers.sea, relief.layers.rivers, relief.layers.lakes) == (True, False, True)

    racetrack = resolve_profile(profiles["racetrack"])
    assert [name for name, on in racetrack.transport.road_categories.items() if on] == ["raceway"]
    assert racetrack.layers.buildings and racetrack.layers.water and racetrack.layers.landcover
    assert racetrack.labels.frame_width_mm > 0 and racetrack.labels.any_label()

    assert resolve_profile(profiles["map"]).terrain.elevation_mode == "flat"


def test_profile_schema_version_is_checked_before_validation():
    assert RenderProfile.model_validate({}).schema_version == PROFILE_SCHEMA_VERSION == 2
    with pytest.raises(ValidationError, match="reads version 2"):
        RenderProfile.model_validate({"schema_version": 1})


def test_print_values_convert_to_world_metres_with_the_scale():
    profile = RenderProfile(relief={"road_recess_mm": 0.5}, base={"thickness_mm": 4})
    at_1_to_10000 = profile.mesh_settings(0.1)
    assert at_1_to_10000.road_recess_m == pytest.approx(5.0)
    assert at_1_to_10000.base_thickness_m == pytest.approx(40.0)
    assert profile.insert_depth_m(0.1) == pytest.approx(10.0)
    # World values do not depend on the scale.
    assert at_1_to_10000.fallback_road_width_m == profile.mesh_settings(1.0).fallback_road_width_m


def test_default_scale_is_a_bounded_print_setting_that_leaves_the_mesh_alone():
    assert RenderProfile().scale.default_denominator == 5000
    assert RenderProfile.model_json_schema()["$defs"]["ScaleProfile"]["group"] == "print"
    with pytest.raises(ValidationError):
        RenderProfile(scale={"default_denominator": 0})
    # The build scale is the request's mm_per_m; the default only seeds the UI.
    assert RenderProfile(scale={"default_denominator": 25000}).mesh_settings(0.2) == RenderProfile().mesh_settings(0.2)


def test_printer_minimums_derive_from_nozzle_and_layer_unless_set():
    printer = RenderProfile(printer={"nozzle_mm": 0.6, "layer_height_mm": 0.12}).printer
    assert printer.effective_minimum_wall_mm() == pytest.approx(1.2)
    assert printer.effective_minimum_relief_mm() == pytest.approx(0.12)
    explicit = RenderProfile(printer={"minimum_wall_mm": 1.0}).printer
    assert explicit.effective_minimum_wall_mm() == 1.0


def test_exaggeration_scales_heights_about_the_sea_datum():
    points = [{"lon": 0, "lat": 0, "elev": e} for e in (-4.0, 0.0, 2.0, 10.0)]
    assert [p["elev"] for p in exaggerate_dem(points, 3.0)] == [-12.0, 0.0, 6.0, 30.0]
    assert [p["elev"] for p in exaggerate_dem(points, 2.0, datum_m=2.0)] == [-10.0, -2.0, 2.0, 18.0]
    assert exaggerate_dem(points, 1.0) is points


def test_resin_printer_minimums_ignore_the_nozzle():
    printer = RenderProfile(printer={"technology": "resin", "nozzle_mm": 0.8,
                                     "pixel_size_mm": 0.035, "layer_height_mm": 0.05}).printer
    assert printer.effective_minimum_wall_mm() == pytest.approx(0.4)
    assert printer.minimum_line_mm() == pytest.approx(0.14)
    assert printer.effective_minimum_relief_mm() == pytest.approx(0.05)
    fdm = RenderProfile(printer={"nozzle_mm": 0.6}).printer
    assert fdm.minimum_line_mm() == pytest.approx(0.6)
    # The thin-part generalisation and the mesher take the resin minimum.
    assert RenderProfile(printer={"technology": "resin"}).mesh_settings(0.2).minimum_wall_m == pytest.approx(2.0)


def test_resin_builtin_is_a_single_vented_hollow_solid():
    resin = next(RenderProfile.model_validate(item["profile"])
                 for item in list_builtin_profiles() if item["id"] == "resin")
    assert resin.printer.is_resin() and resin.printer.layer_height_mm == pytest.approx(0.05)
    assert resin.base.hollow and resin.base.vents
    assert resin.output.assembly_mode == "single_watertight_solid"
    # Its own relief settings do not trip its own printability checks.
    assert resin.relief.rail_indication_width_mm >= resin.printer.minimum_line_mm()
    assert resin.relief.sidewalk_curb_reveal_mm >= resin.printer.effective_minimum_relief_mm()


def test_builtins_leave_the_assembly_gap_off():
    builtins = [RenderProfile.model_validate(item["profile"]) for item in list_builtin_profiles()]
    assert not any(profile.output.assembly_gap_enabled for profile in builtins)


def test_finishing_only_values_do_not_reach_the_model_build():
    """Every value the model cache key leaves out must leave the build's
    inputs unchanged."""
    from app.main import model_profile_json
    base = RenderProfile()
    changed = RenderProfile.model_validate({
        **base.model_dump(mode="json"), "name": "Other", "description": "x",
        "labels": {"frame_width_mm": 4, "title": True, "coordinates": True, "scale_bar": True,
                   "scale_ratio": True, "north_arrow": True, "text_height_mm": 8,
                   "emboss_mm": 1.0},
        "tiling": {"join": "dovetails", "margin_mm": 10},
        "printer": {**base.printer.model_dump(mode="json"), "bed_width_mm": 100, "bed_depth_mm": 90},
        "base": {**base.base.model_dump(mode="json"), "edge": "bottom_chamfer", "chamfer_mm": 1.0,
                 "hollow": True, "hollow_wall_mm": 3.0, "vents": True, "vent_size_mm": 4.0},
    })
    assert model_profile_json(changed) == model_profile_json(base)
    for mm_per_m in (1.0, 0.2):
        assert changed.mesh_settings(mm_per_m) == base.mesh_settings(mm_per_m)
        assert changed.insert_depth_m(mm_per_m) == base.insert_depth_m(mm_per_m)
    assert changed.layers == base.layers


def test_assignments_past_the_last_filament_slot_fall_back_to_the_default():
    profile = RenderProfile.model_validate({
        "printer": {"filament_slots": 2},
        "output": {"part_extruders": {"terrain": 2, "road": 3}},
        "landcover": {"materials": {**DEFAULT_LANDCOVER_MATERIALS,
                                    "woods": {"color": "#3d6b35", "extruder": 1},
                                    "grass": {"color": "#66c47a", "extruder": 4}}},
    })
    assert profile.output.part_extruders["terrain"] == 2
    assert profile.output.part_extruders["road"] == 0
    assert profile.landcover.materials["woods"].extruder == 1
    assert profile.landcover.materials["grass"].extruder == 0
