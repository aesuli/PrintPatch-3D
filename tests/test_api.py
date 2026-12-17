"""End-to-end API tests with mocked OSM + DEM (no network)."""

import time

import pytest

import app.main as main
from app.models import Patch
from app.render_profiles import (
    list_builtin_profiles,
    PRINTER_PRESETS,
    PrinterProfile,
    RenderProfile,
)
from app.services.dem import DEMSource
from app.services.geo import axis_aligned_patch_metrics
from app.services.osm import OSMSource
from tests.helpers import API_BUILDING, API_PATCH, API_ROAD, make_scene, read_3mf


def test_scene_profile_filters_aeroway_categories_independently():
    scene = make_scene(
        {**API_ROAD, "properties": {**API_ROAD["properties"], "osm_id": 20,
                                  "tags": {"aeroway": "runway"}}},
        {**API_ROAD, "properties": {**API_ROAD["properties"], "osm_id": 21,
                                  "tags": {"aeroway": "taxiway"}}},
    )
    profile = RenderProfile(transport={
        "aeroway_categories": {"runway": False, "taxiway": True},
    })

    filtered = main._scene_for_profile(scene, profile)

    assert [feature.tags["aeroway"] for feature in filtered.features] == ["runway", "taxiway"]
    assert filtered.features[0].is_renderable is False
    assert filtered.features[0].decisions[-1].reason == "transport_category_disabled"
    assert filtered.features[1].is_renderable is True
_WATER = {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": [[
        [-0.12755, 51.50075], [-0.12745, 51.50075],
        [-0.12745, 51.50085], [-0.12755, 51.50085], [-0.12755, 51.50075],
    ]]},
    "properties": {"osm_id": 3, "osm_type": "way", "tags": {"natural": "water"}},
}
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_extract_returns_features_and_dem(client):
    r = client.post("/extract", json=API_PATCH)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["patch"] == {**API_PATCH["patch"], "shape": "rectangle"}
    assert d["bbox"]["west"] < API_PATCH["patch"]["center"]["lon"]
    assert d["area_m2"] > 0
    assert d["stats"]["buildings"] == 1
    assert d["stats"]["roads"] == 1
    assert d["lod"] == "high"  # mm_per_m 1.0 is 1:1 000
    assert len(d["dem_points"]) == 3
    # Height estimated onto the building
    b = next(f for f in d["osm_features"]["features"]
             if f["properties"]["tags"].get("building"))
    assert b["properties"]["height_estimated"] == 14
    assert b["properties"]["height_source"] == "height"
    assert b["properties"]["min_height_estimated"] == 0
    assert b["properties"]["min_height_source"] == "ground"
    assert b["properties"]["rendering_decisions"][0]["status"] == "rendered"
    assert b["properties"]["resolved_measurements"][0] == {
        "name": "height", "value": 14.0, "unit": "m",
        "source": "height", "confidence": "tagged",
    }
    road = next(f for f in d["osm_features"]["features"]
                if f["properties"]["tags"].get("highway"))
    road_measurements = {
        item["name"]: item for item in road["properties"]["resolved_measurements"]
    }
    assert road_measurements["surface_width"]["value"] == 5.5
    assert road_measurements["surface_width"]["source"] == (
        "profile:road_widths_m.residential"
    )
    assert d["effective_profile"]["name"] == "Default"


def test_extract_counts_water_features(client, monkeypatch):
    monkeypatch.setattr(
        OSMSource, "_query_source",
        lambda self, bbox, want: [API_BUILDING, API_ROAD, _WATER],
    )

    response = client.post("/extract", json=API_PATCH)

    assert response.status_code == 200
    assert response.json()["stats"]["water"] == 1


def test_extract_returns_landcover_regions_and_terrain_material(client, monkeypatch):
    park = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[
            [-0.1277, 51.5006], [-0.1273, 51.5006],
            [-0.1273, 51.5010], [-0.1277, 51.5010], [-0.1277, 51.5006],
        ]]},
        "properties": {"osm_id": 4, "osm_type": "way", "tags": {"leisure": "park"}},
    }
    monkeypatch.setattr(OSMSource, "_query_source",
                        lambda self, bbox, want: [API_BUILDING, API_ROAD, park])

    body = client.post("/extract", json=API_PATCH).json()
    off = client.post("/extract", json={**API_PATCH, "profile": {
        "layers": {"landcover": False}}}).json()

    landcover = body["landcover"]
    # The park covers the whole patch around the building and the road.
    assert landcover["terrain_material"] == "grass"
    assert [f["properties"]["material"] for f in landcover["regions"]["features"]] == ["grass"]
    stats = landcover["stats"]
    assert stats["coverage_share"]["grass"] > 0.99
    assert stats["visible_ground_m2"] < body["area_m2"]
    park_inclusion = next(f["properties"]["inclusion"] for f in body["osm_features"]["features"]
                          if f["properties"]["tags"].get("leisure") == "park")
    assert park_inclusion["status"] == "rendered"
    assert off["landcover"] is None
    assert body["decision_summary"]["categories"]["landcover"]["included"] == 1


def test_extract_preview_uses_the_flat_sea_datum(client, monkeypatch):
    coastline = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [-0.12755, 51.5006], [-0.12755, 51.5010],
        ]},
        "properties": {"osm_id": 4, "osm_type": "way",
                       "tags": {"natural": "coastline"}},
    }
    monkeypatch.setattr(
        OSMSource, "_query_source", lambda self, bbox, want: [coastline],
    )
    # West of the coastline is land, east of it is sea with a deep seabed.
    monkeypatch.setattr(
        DEMSource, "sample_grid",
        lambda self, bbox, resolution_m=None, **_: [
            {"lat": 51.5008, "lon": -0.12758, "elev": 40.0},
            {"lat": 51.5008, "lon": -0.12745, "elev": -300.0},
        ],
    )

    body = client.post("/extract", json=API_PATCH).json()

    elevations = {point["lon"]: point["elev"] for point in body["dem_points"]}
    assert elevations[-0.12745] == 0.0
    # The land sample is a few metres from the shore, so the bank is eased.
    assert 0.0 < elevations[-0.12758] < 40.0
    assert body["stats"]["coast"]["bathymetry_samples_excluded"] == 1


def test_extract_rejects_bad_patch(client):
    r = client.post("/extract", json={"patch": {
        "center": {"lon": 5, "lat": 5}, "width_m": -1,
        "height_m": 100, "rotation_deg": 0,
    }})
    assert r.status_code == 422


def test_export_stl_end_to_end(client):
    r = client.post("/export", json={**API_PATCH, "format": "stl"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["bytes"] > 0
    assert d["filename"].endswith(".stl")
    assert d["stats"]["building_meshes"] == 1
    assert d["stats"]["mm_per_m"] == 1
    assert d["stats"]["scale_denominator"] == 1000
    per_feature = d["stats"]["feature_decisions"]["per_feature"]
    assert {item["scene_id"] for item in per_feature} == {"way/1", "way/2"}
    assert all(item["status"] == "rendered" for item in per_feature)
    building_report = next(item for item in per_feature if item["scene_id"] == "way/1")
    assert building_report["measurements"][0]["source"] == "height"
    # Download link actually serves bytes
    dl = client.get(d["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 0


@pytest.mark.parametrize("mode", ["fixed", "flat_fixed"])
def test_export_accepts_insert_depth_options(client, mode):
    response = client.post(
        "/export",
        json={
            **API_PATCH,
            "format": "stl",
            "profile": {"base": {"insert_depth_mode": mode, "insert_depth_mm": 1.5}},
        },
    )

    assert response.status_code == 200, response.text
    profile = response.json()["stats"]["effective_profile"]
    assert {k: profile["base"][k] for k in ("thickness_mm", "insert_depth_mode", "insert_depth_mm")} == {
        "thickness_mm": 3.0, "insert_depth_mode": mode, "insert_depth_mm": 1.5,
    }


def test_export_uses_the_supplied_profile(client):
    response = client.post(
        "/export",
        json={
            **API_PATCH,
            "format": "stl",
            "profile": {
                "name": "No buildings",
                "layers": {"buildings": False, "roads": False},
            },
        },
    )

    assert response.status_code == 200, response.text
    stats = response.json()["stats"]
    assert stats["effective_profile"]["name"] == "No buildings"
    assert stats["building_meshes"] == 0
    assert stats["road_meshes"] == 0


@pytest.fixture()
def ramp_dem(monkeypatch):
    """A 3×3 DEM on the patch bbox rising west→east from 10 to 15 m."""
    bbox = axis_aligned_patch_metrics(Patch(**API_PATCH["patch"]), None)
    lons = [bbox.west, (bbox.west + bbox.east) / 2, bbox.east]
    lats = [bbox.south, (bbox.south + bbox.north) / 2, bbox.north]
    grid = [
        {"lon": lon, "lat": lat, "elev": 10.0 + 2.5 * i}
        for i, lon in enumerate(lons) for lat in lats
    ]
    monkeypatch.setattr(DEMSource, "sample_grid",
                        lambda self, bbox, resolution_m=None, **_: grid)


def _model_height(client, mm_per_m=1.0, **profile):
    r = client.post("/export", json={
        **API_PATCH, "format": "stl", "mm_per_m": mm_per_m,
        "profile": {"layers": {"buildings": False, "roads": False}, **profile},
    })
    assert r.status_code == 200, r.text
    return r.json()["stats"]["model_size_mm"][2]


def test_export_base_thickness_is_in_printed_mm(client, ramp_dem):
    # 5 m of relief plus the base, whose printed thickness ignores the scale.
    assert _model_height(client, 1.0) == pytest.approx(5.0 + 3.0, abs=0.01)
    assert _model_height(client, 2.0) == pytest.approx(10.0 + 3.0, abs=0.01)
    assert _model_height(client, 1.0, base={"thickness_mm": 6.0}) == pytest.approx(
        5.0 + 6.0, abs=0.01)


def test_vertical_exaggeration_scales_terrain_relief(client, ramp_dem):
    # Heights scale about sea level, so the 5 m relief doubles.
    assert _model_height(client, relief={"vertical_exaggeration": 2.0}) == pytest.approx(
        10.0 + 3.0, abs=0.01)


def test_export_rejects_unknown_or_unsupported_profile_schema(client):
    unknown_field = client.post(
        "/export",
        json={**API_PATCH, "profile": {"unknown": True}},
    )
    old_schema = client.post(
        "/export",
        json={**API_PATCH, "profile": {"schema_version": 1}},
    )

    assert unknown_field.status_code == 422
    assert old_schema.status_code == 422


def test_export_3mf_end_to_end(client):
    r = client.post("/export", json={**API_PATCH, "format": "3mf"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["filename"].endswith(".3mf")
    download = client.get(data["download_url"])
    assert download.status_code == 200
    assert download.content.startswith(b"PK")


def test_profiles_endpoint_lists_read_only_builtins(client):
    body = client.get("/profiles").json()

    assert body["schema_version"] == 2
    assert [item["name"] for item in body["profiles"]][0] == "Default"
    assert all(RenderProfile.model_validate(item["profile"]) for item in body["profiles"])


def test_profile_validation_returns_resolved_profile_and_flags_builtin_names(client):
    ok = client.post("/profiles/validate", json={"name": "default", "layers": {"roads": False}})
    other = client.post("/profiles/validate", json={"schema_version": 3})
    unsafe = client.post("/profiles/validate", json={"overpass_query": "nwr"})

    assert ok.status_code == 200
    assert ok.json()["name_is_builtin"] is True
    assert ok.json()["profile"]["layers"]["roads"] is False
    assert ok.json()["profile"]["transport"]["road_widths_m"]["residential"] == 5.5
    assert other.status_code == 422 and "version 2" in other.json()["detail"]
    assert unsafe.status_code == 422


_RIVER = {
    "type": "Feature",
    "geometry": {"type": "LineString", "coordinates": [
        [-0.12755, 51.5006], [-0.12755, 51.5010],
    ]},
    "properties": {"osm_id": 5, "osm_type": "way",
                   "tags": {"waterway": "river"}},
}


def test_extract_and_export_agree_on_inclusion_and_summary(client, monkeypatch):
    monkeypatch.setattr(
        OSMSource, "_query_source",
        lambda self, bbox, want: [API_BUILDING, API_ROAD, _WATER, _RIVER],
    )
    profile = {"name": "No rivers", "layers": {"rivers": False, "roads": False}}

    extract = client.post("/extract", json={**API_PATCH, "profile": profile}).json()
    export = client.post(
        "/export", json={**API_PATCH, "format": "stl", "profile": profile},
    ).json()

    inclusion = {
        f["properties"]["scene_id"]: f["properties"]["inclusion"]
        for f in extract["osm_features"]["features"]
    }
    assert inclusion["way/2"]["reason"] == "roads_disabled"
    assert inclusion["way/5"] == {
        "status": "omitted", "reason": "rivers_disabled", "stage": "mesh",
    }
    assert inclusion["way/1"]["status"] == "rendered"
    exported = {item["scene_id"]: item["status"]
                for item in export["stats"]["feature_decisions"]["per_feature"]}
    assert exported == {key: value["status"] for key, value in inclusion.items()}
    assert (extract["decision_summary"]["categories"]
            == export["stats"]["decision_summary"]["categories"])
    summary = extract["decision_summary"]
    assert summary["categories"]["buildings"]["included"] == 1
    assert summary["categories"]["water"]["omitted"] == 1
    assert {item["reason"] for item in summary["omitted"]} == {
        "roads_disabled", "rivers_disabled",
    }


def test_summary_warns_about_empty_and_unapplied_profiles(client):
    empty = client.post("/extract", json={**API_PATCH, "profile": {
        "layers": {name: False for name in (
            "terrain", "buildings", "roads", "water", "sea", "rivers",
            "lakes", "railways", "walls", "structures", "landcover",
        )},
    }}).json()["decision_summary"]
    shallow = client.post("/extract", json={**API_PATCH, "mm_per_m": 0.01, "profile": {
        "relief": {"road_recess_mm": 0.05},
        "printer": {"bed_width_mm": 0.1, "bed_depth_mm": 0.1},
    }}).json()["decision_summary"]

    assert [w["code"] for w in empty["warnings"] if w["severity"] == "error"] == ["nothing_enabled"]
    codes = [w["code"] for w in shallow["warnings"]]
    assert {"relief_below_minimum", "roads_below_minimum_wall", "exceeds_bed"} <= set(codes)
    assert shallow["totals"]["inferred"] >= 1


def test_summary_warns_about_resin_hollow_without_vents_and_thin_lines(client):
    summary = client.post("/extract", json={**API_PATCH, "profile": {
        "printer": {"technology": "resin", "pixel_size_mm": 0.05},
        "base": {"hollow": True},
        "relief": {"rail_indication_width_mm": 0.15},
    }}).json()["decision_summary"]
    by_code = {w["code"]: w for w in summary["warnings"]}
    assert {"resin_hollow_without_vents", "resin_separate_parts"} <= set(by_code)
    if "rail_indication_too_thin" in by_code:
        assert "0.2 mm resin minimum line" in by_code["rail_indication_too_thin"]["message"]
    vented = client.post("/extract", json={**API_PATCH, "profile": {
        "printer": {"technology": "resin"}, "base": {"hollow": True, "vents": True},
        "output": {"assembly_mode": "single_watertight_solid"},
    }}).json()["decision_summary"]
    assert not {"resin_hollow_without_vents", "resin_separate_parts"} & {w["code"] for w in vented["warnings"]}


def test_profile_schema_groups_sections_for_the_dialog(client):
    schema = client.get("/profiles/schema").json()
    defs = schema["$defs"]
    assert defs["TransportProfile"]["group"] == "place"
    assert defs["ReliefProfile"]["group"] == "print"
    recess = defs["ReliefProfile"]["properties"]["road_recess_mm"]
    assert recess["title"] == "Road recess" and recess["default"] == 0.4


def test_download_can_set_a_clean_save_name(client):
    url = client.post("/export", json={**API_PATCH, "format": "stl"}).json()["download_url"]
    named = client.get(url, params={"as": "my patch/../x.stl"})
    assert named.status_code == 200
    assert 'filename="my-patch-x.stl"' in named.headers["content-disposition"]
    wrong_suffix = client.get(url, params={"as": "evil.html"})
    assert ".stl" in wrong_suffix.headers["content-disposition"]


def test_printer_technology_carries_presets_for_the_dialog(client):
    schema = client.get("/profiles/schema").json()
    technology = schema["$defs"]["PrinterProfile"]["properties"]["technology"]
    assert technology["presets"] == PRINTER_PRESETS
    assert set(technology["presets"]) == set(technology["enum"])
    # The FDM preset is the default printer, so switching back restores it.
    defaults = PrinterProfile().model_dump()
    assert all(defaults[key] == value for key, value in PRINTER_PRESETS["fdm"].items())


_WOOD = {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": [[
        [-0.1277, 51.5006], [-0.12752, 51.5006],
        [-0.12752, 51.5010], [-0.1277, 51.5010], [-0.1277, 51.5006],
    ]]},
    "properties": {"osm_id": 6, "osm_type": "way", "tags": {"natural": "wood"}},
}


def test_export_draws_landcover_materials_as_named_parts(client, monkeypatch):
    monkeypatch.setattr(OSMSource, "_query_source", lambda self, bbox, want: [API_ROAD, _WOOD])
    profile = {"printer": {"filament_slots": 3}, "landcover": {
        "materials": {"forest green": {"color": "#224422", "extruder": 3},
                      "urban": {"color": "#bbbbbb", "extruder": 2}},
        "classes": {name: "off" for name in RenderProfile().landcover.classes} | {"wood": "forest green"},
    }}
    r = client.post("/export", json={**API_PATCH, "format": "3mf", "mm_per_m": 5, "profile": profile})
    assert r.status_code == 200, r.text
    stats = r.json()["stats"]["landcover"]
    colours, objects, config = read_3mf(client.get(r.json()["download_url"]).content)

    # The wood covers less than unmapped ground: an inset, terrain stays plain.
    assert stats["terrain_material"] == "plain"
    assert stats["insets"]["materials"]["forest green"]["part"] == "landcover_01"
    assert colours["forest green"] == "#224422FF"
    # The road cuts the wood in two.
    assert sorted(n for n in objects if n.startswith("forest green")) == [
        "forest green_001", "forest green_002"]
    assert 'value="forest green"' in config and 'key="extruder" value="3"' in config
    # Unused material slots are not declared.
    assert "urban" not in colours and not any(n.startswith("landcover_") for n in colours)

    # Fixed as the terrain's material: no inset, the terrain takes its colour and slot.
    profile["landcover"]["terrain_material"] = "forest green"
    r = client.post("/export", json={**API_PATCH, "format": "3mf", "mm_per_m": 5, "profile": profile})
    colours, objects, config = read_3mf(client.get(r.json()["download_url"]).content)
    assert not any(n.startswith("forest green") for n in objects)
    assert colours["terrain"] == "#224422FF"


def test_single_solid_export_skips_landcover(client, monkeypatch):
    monkeypatch.setattr(OSMSource, "_query_source", lambda self, bbox, want: [API_ROAD, _WOOD])
    r = client.post("/export", json={**API_PATCH, "format": "stl", "mm_per_m": 5, "profile": {
        "output": {"assembly_mode": "single_watertight_solid"}}})
    assert r.status_code == 200, r.text
    assert r.json()["stats"]["landcover"] == {"enabled": False, "reason": "single_solid"}


def test_resin_export_writes_no_filament_slots(client):
    resin = next(item["profile"] for item in list_builtin_profiles() if item["id"] == "resin")
    resin["output"]["part_extruders"] = {"terrain": 1}
    response = client.post("/export", json={**API_PATCH, "format": "3mf", "mm_per_m": 4, "profile": resin})
    assert response.status_code == 200, response.text
    assert "hollow" in response.json()["stats"]["finishing"]
    _colours, _objects, config = read_3mf(client.get(response.json()["download_url"]).content)
    assert config == ""


@pytest.mark.parametrize("denominator, lod", [(10_000, "high"), (25_000, "med"), (50_000, "low")])
def test_extract_picks_detail_from_the_print_scale(client, denominator, lod):
    small = client.post("/extract", json={**API_PATCH, "mm_per_m": 1000 / denominator})
    assert small.status_code == 200, small.text
    assert small.json()["lod"] == lod
    chosen = client.post("/extract", json={**API_PATCH, "mm_per_m": 1000 / denominator, "lod": "high"})
    assert chosen.json()["lod"] == "high"


def _builtin(name):
    return next(RenderProfile.model_validate(item["profile"])
                for item in list_builtin_profiles() if item["id"] == name)


def _patch_bbox(side_m, lod="low"):
    from app.services.geo import patch_metrics
    return patch_metrics(Patch(center={"lon": 9.3, "lat": 40.0}, width_m=side_m,
                               height_m=side_m, rotation_deg=0), lod)


def test_osm_request_downloads_only_what_the_profile_uses():
    assert main.osm_request(_builtin("default"), _patch_bbox(1000, "high"))["want"] == (
        "buildings", "roads", "water", "landuse", "railways", "structures")
    # Terrain only: footprints and breaklines shape a fine grid...
    assert main.osm_request(_builtin("terrain_only"), _patch_bbox(1000, "high"))["want"] == (
        "buildings", "structures")
    # ...but not a coarse one, which then needs nothing from OSM.
    assert main.osm_request(_builtin("terrain_only"), _patch_bbox(50_000))["want"] == ()
    hydrology = main.osm_request(_builtin("hydrology_and_coast"), _patch_bbox(50_000))
    assert hydrology["want"] == ("water", "structures")
    # Relief keeps the sea and lakes but not the rivers' many streams.
    assert main.osm_request(_builtin("topographic_relief"), _patch_bbox(50_000))["want"] == (
        "lakes", "coast")


def test_osm_request_limits_roads_to_the_enabled_categories():
    profile = RenderProfile(transport={"road_categories": {"local": False, "access": False, "active": False}})
    road_types = main.osm_request(profile, _patch_bbox(1000, "high"))["road_types"]
    assert "primary" in road_types and "residential" not in road_types and "footway" not in road_types


def test_patches_up_to_100_km_a_side_are_accepted(client, monkeypatch):
    monkeypatch.setattr(OSMSource, "count", lambda self, bbox, want, road_types=None: {})
    body = {"patch": {"center": {"lon": 9.3, "lat": 40.0}, "width_m": 100_000, "height_m": 60_000,
                      "rotation_deg": 0}, "profile": _builtin("terrain_only").model_dump(mode="json"),
            "mm_per_m": 0.0025}
    assert client.post("/estimate", json=body).status_code == 200
    body["patch"]["width_m"] = 100_500  # beyond the 0.1 % rounding margin
    response = client.post("/estimate", json=body)
    assert response.status_code == 413 and "100 km" in response.json()["detail"]


def test_estimate_reports_the_grid_and_what_costs_most(client, monkeypatch):
    monkeypatch.setattr(OSMSource, "count", lambda self, bbox, want, road_types=None:
                        {"buildings": 150_000, "roads": 10_000} if "buildings" in want else {})
    patch = {"center": {"lon": 9.3, "lat": 40.0}, "width_m": 100_000, "height_m": 100_000, "rotation_deg": 0}
    default = client.post("/estimate", json={"patch": patch, "mm_per_m": 0.0025}).json()
    assert default["level"] == "very_long"
    assert default["parts"][0]["family"] == "buildings"
    assert default["grid_points"] <= 25_000

    terrain = client.post("/estimate", json={
        "patch": patch, "mm_per_m": 0.0025,
        "profile": _builtin("terrain_only").model_dump(mode="json")}).json()
    assert terrain["counts"] == {}
    assert 95_000 < terrain["grid_points"] <= 100_000
    assert terrain["grid_spacing_m"] == pytest.approx(316, rel=0.02)
    assert terrain["level"] == "ok"


def test_estimate_builds_only_the_families_the_profile_turns_into_parts():
    from app.services.estimate import built_families, estimate_cost
    relief = _builtin("topographic_relief").layers
    assert "buildings" not in built_families(relief)
    counts = {"buildings": 7000, "water": 80}
    ground_only = estimate_cost(100_000, counts, built_families(relief))
    built = estimate_cost(100_000, counts)
    # Footprints fetched only to flatten the ground cost preview time, not build time.
    assert ground_only["preview_s"] == built["preview_s"]
    assert ground_only["build_s"] * 5 < built["build_s"]
    assert [p["family"] for p in ground_only["parts"]][0] == "terrain"
    assert sum(p["seconds"] for p in built["parts"]) == pytest.approx(built["build_s"], abs=2)


def test_minor_waterways_are_left_out_at_small_scales():
    hydrology = _builtin("hydrology_and_coast")
    assert hydrology.generalisation.minor_waterways_up_to == 25_000
    bbox = _patch_bbox(50_000)
    assert main.osm_request(hydrology, bbox, 1000 / 25_000)["want"] == ("water", "structures")
    assert main.osm_request(hydrology, bbox, 1000 / 50_000)["want"] == (
        "lakes", "major_rivers", "coast", "structures")
    scene = make_scene(
        {**API_ROAD, "properties": {**API_ROAD["properties"], "osm_id": 30, "tags": {"waterway": "stream"}}},
        {**API_ROAD, "properties": {**API_ROAD["properties"], "osm_id": 31, "tags": {"waterway": "river"}}},
    )
    small = main._scene_for_profile(scene, hydrology, 1000 / 50_000)
    assert small.features[0].decisions[-1].reason == "minor_waterway_at_scale"
    assert small.features[1].is_renderable
    large = main._scene_for_profile(scene, hydrology, 1000 / 10_000)
    assert all(d.reason != "minor_waterway_at_scale" for d in large.features[0].decisions)


def test_old_exports_are_deleted(client):
    import os
    downloads = main.settings.downloads_dir
    old, new = downloads / "old.stl", downloads / "new.stl"
    old.write_bytes(b"x" * 10)
    new.write_bytes(b"y")
    week_ago = time.time() - main.settings.exports_keep_s - 60
    os.utime(old, (week_ago, week_ago))

    assert main.prune_exports() == {"deleted": 1, "freed_bytes": 10}
    assert not old.exists() and new.exists()

    response = client.post("/regions/delete-exports", json={})
    assert response.status_code == 200
    assert response.json()["result"] == {"deleted": 1, "freed_bytes": 1}
    assert not new.exists()
