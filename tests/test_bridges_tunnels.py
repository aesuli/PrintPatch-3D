"""Bridges, elevated roads and tunnels."""

import numpy as np
import trimesh
import pytest
from shapely.geometry import LineString, Point, Polygon

from app.services.geo import lonlat_to_m
from app.services.bridges import build_bridge_mesh
from app.services.mesh import build_full_mesh
from app.services.parts import PART_COLORS
from app.services.surfaces import _surface_zones
from app.services.transport import _road_surface_geometry
from app.services.scene import Scene
from tests.helpers import Frame, london_bbox, london_dem, make_scene, part
from app.render_profiles import MeshSettings

F = Frame(12.5, 41.9)
ll, way = F.ll, F.line
BBOX = F.square_bbox(200.0)


def flat_dem():
    return F.dem(10.0, -200, -200, 200, 200, 20.0)

def viaduct(below):
    """A 160 m road bridge over a way crossing at x = 0."""
    return [
        way([(-190, 0), (-80, 0)], highway="primary"),
        way([(-80, 0), (80, 0)], highway="primary", bridge="yes", layer="1"),
        way([(80, 0), (190, 0)], highway="primary"),
        below,
    ]


def build(features, mode):
    return build_full_mesh(
        BBOX, flat_dem(), make_scene(*features), include_buildings=False,
        render_defaults=MeshSettings(bridge_below=mode, bridge_pier_spacing_m=30.0),
    )


def bridge_faces(mesh):
    colour = tuple(PART_COLORS["bridge"][:3])
    return np.asarray([
        i for i, c in enumerate(mesh.visual.face_colors)
        if tuple(c[:3]) == colour
    ])


def origin():
    b = BBOX
    return ((b.west + b.east) / 2, (b.south + b.north) / 2)


def low_bridge_xy(mesh, below_z):
    """Plan points of bridge geometry lower than ``below_z``."""
    faces = bridge_faces(mesh)
    centres = mesh.triangles_center[faces]
    return centres[centres[:, 2] < below_z][:, :2]


def test_open_viaduct_stands_on_piers_off_the_road_below():
    below = way([(0, -150), (0, 150)], highway="residential")
    mesh, stats = build(viaduct(below), "open")
    report = stats["below_bridges"]
    assert report["mode"] == "open"
    # 160 m at 30 m: piers every ~27 m, the low ends excepted.
    assert report["generated_piers"] >= 3
    # Nothing of the bridge stands on the road below (6 m wide + margin).
    low = low_bridge_xy(mesh, 2.0)
    assert len(low) > 0
    road_x = lonlat_to_m(*ll(0, 0), origin())[0]
    assert np.all(np.abs(low[:, 0] - road_x) > 3.5)


def test_solid_viaduct_is_filled_but_stays_open_over_a_railway():
    below = way([(0, -150), (0, 150)], railway="rail")
    mesh, stats = build(viaduct(below), "solid_on_land")
    assert stats["below_bridges"]["filled_decks"] >= 1
    assert stats["below_bridges"]["generated_piers"] == 0
    low = low_bridge_xy(mesh, 2.0)
    rail_x = lonlat_to_m(*ll(0, 0), origin())[0]
    # Filled to the ground along the bridge ...
    assert np.any(np.abs(low[:, 0] - rail_x) > 40)
    # ... but not over the railway.
    assert np.all(np.abs(low[:, 0] - rail_x) > 2.0)


def assert_no_overlap(mesh, a, b):
    """The ``a`` and ``b`` parts of ``mesh`` share no volume."""
    shared = trimesh.boolean.intersection(
        [part(mesh, a), part(mesh, b)], engine="manifold"
    )
    assert shared.is_empty or shared.volume < 1e-6


def test_solid_everywhere_fills_a_viaduct_over_a_railway():
    below = way([(0, -150), (0, 150)], railway="rail")
    mesh, stats = build(viaduct(below), "solid_everywhere")
    report = stats["below_bridges"]
    assert report["filled_decks"] >= 1
    assert report["generated_piers"] == 0
    # Filled down to the ground over the railway too.
    low = low_bridge_xy(mesh, 2.0)
    rail_x = lonlat_to_m(*ll(0, 0), origin())[0]
    assert np.any(np.abs(low[:, 0] - rail_x) < 1.0)
    # The bridge owns the volume it shares with the track and the ground.
    assert_no_overlap(mesh, "bridge", "railway")
    assert_no_overlap(mesh, "bridge", "terrain")


def test_solid_everywhere_fills_a_railway_bridge_over_a_river():
    river = F.area((-15, -190, 15, 190), natural="water", water="river")
    features = [
        way([(-190, 0), (-60, 0)], railway="rail"),
        way([(-60, 0), (60, 0)], railway="rail", bridge="yes", layer="1"),
        way([(60, 0), (190, 0)], railway="rail"),
        river,
    ]
    mesh, stats = build(features, "solid_everywhere")
    assert stats["below_bridges"]["filled_decks"] >= 1
    # Over the river the fill reaches below the water surface: no gap.
    water_top = part(mesh, "water").bounds[1][2]
    river_x = lonlat_to_m(*ll(0, 0), origin())[0]
    low = low_bridge_xy(mesh, water_top)
    assert np.any(np.abs(low[:, 0] - river_x) < 5.0)
    # A railway bridge (deck and rail colours) owns its overlap too.
    assert_no_overlap(mesh, "bridge", "water")


def test_ground_mode_lowers_a_viaduct_over_a_road():
    below = way([(0, -150), (0, 150)], highway="residential")
    _mesh, stats = build(viaduct(below), "ground")
    report = stats["below_bridges"]
    assert report["lowered_ways"] == 1
    assert report["kept_over_water_or_railway"] == 0
    assert stats["bridge_meshes"] == 0


def test_ground_mode_keeps_a_bridge_over_a_railway():
    below = way([(0, -150), (0, 150)], railway="rail")
    _mesh, stats = build(viaduct(below), "ground")
    report = stats["below_bridges"]
    assert report["lowered_ways"] == 0
    assert report["kept_over_water_or_railway"] == 1
    assert stats["bridge_meshes"] >= 1
    assert report["generated_piers"] >= 1


def test_bridge_road_preserves_water_and_creates_a_separate_deck():
    features = {"features": [
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12754, 51.50071], [-0.12746, 51.50071],
            [-0.12746, 51.50089], [-0.12754, 51.50089],
            [-0.12754, 51.50071],
        ]]}, "properties": {"tags": {
            "natural": "water", "water": "river",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "highway": "residential", "bridge": "yes", "layer": "1",
        }}},
    ]}

    zones = _surface_zones(london_bbox(), Scene.from_geojson(features))
    assert zones["road"] is None
    assert zones["water"] is not None
    assert zones["water"].covers(Point(-0.1275, 51.5008))

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False
    )

    assert stats["bridge_meshes"] == 1
    assert stats["bridge_abutment_meshes"] >= 1
    assert stats["feature_decisions"]["rendered_bridge_abutments"] >= 1
    assert stats["water_meshes"] == 1
    assert stats["feature_decisions"]["rendered_bridges"] == 1
    assert (92, 92, 92, 255) in {
        tuple(color) for color in mesh.visual.face_colors
    }
    bridge_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (92, 92, 92, 255)
    ]
    bridge = mesh.submesh([bridge_faces], append=True, repair=False)
    assert bridge.is_watertight


def test_bridge_abutments_can_be_disabled():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "highway": "residential", "bridge": "yes",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {"highway": "primary"}}},
    ]}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
        render_defaults=MeshSettings(bridge_abutments=False),
    )

    assert stats["bridge_meshes"] == 1
    assert stats["bridge_abutment_meshes"] == 0


def test_mapped_bridge_support_reaches_solved_deck_underside():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "highway": "residential", "bridge": "yes",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {"highway": "primary"}}},
        {"geometry": {"type": "Point", "coordinates": [
            -0.12753, 51.5008,
        ]}, "properties": {"tags": {
            "bridge:support": "pier", "diameter": "1.2",
        }}},
    ]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
    )

    assert mesh.is_watertight
    assert stats["bridge_support_meshes"] == 1
    assert stats["feature_decisions"]["source_bridge_supports"] == 1
    assert stats["feature_decisions"]["rendered_bridge_supports"] == 1


def test_railway_bridge_preserves_crossed_road_and_creates_a_deck():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {
            "railway": "rail", "bridge": "yes", "layer": "1",
            "gauge": "1435",
        }}},
    ]}

    zones = _surface_zones(london_bbox(), Scene.from_geojson(features))
    assert zones["road"] is not None
    assert zones["road"].covers(Point(-0.1275, 51.5008))
    assert zones["railway"] is None

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False
    )

    assert stats["road_meshes"] == 1
    assert stats["bridge_meshes"] == 1
    assert stats["road_bridge_meshes"] == 0
    assert stats["railway_bridge_meshes"] == 1
    assert stats["rail_indication_meshes"] == 2
    assert stats["feature_decisions"]["rendered_rail_indications"] == 2
    assert stats["feature_decisions"]["source_bridge_railways"] == 1
    assert "railway_bridge" not in stats["feature_decisions"]["omitted"]
    assert stats["bridge_clearance_sources"]["road"] == 1
    assert (92, 92, 92, 255) in {
        tuple(color) for color in mesh.visual.face_colors
    }


def test_bridge_footprints_have_flat_transition_caps():
    line = LineString([
        (-0.12755, 51.5008), (-0.12745, 51.5008),
    ])
    footprint = _road_surface_geometry(
        line, {"highway": "primary"}, cap_style=2
    )

    assert footprint.bounds[0] == pytest.approx(line.bounds[0])
    assert footprint.bounds[2] == pytest.approx(line.bounds[2])

    one_sided = _road_surface_geometry(
        line,
        {"highway": "primary"},
        flat_endpoint_coordinates={
            tuple(round(value, 10) for value in line.coords[0])
        },
    )
    assert one_sided.bounds[0] == pytest.approx(line.bounds[0])
    assert one_sided.bounds[2] > line.bounds[2]


def test_mapped_bridge_outline_uses_nearest_carrier_profile():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.50077], [-0.12741, 51.50077],
        ]}, "properties": {"tags": {
            "highway": "primary", "bridge": "yes",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.50083], [-0.12741, 51.50083],
        ]}, "properties": {"tags": {
            "highway": "primary", "bridge": "yes",
        }}},
    ]}
    scene = Scene.from_geojson(features)
    low, high = scene.features
    dem = [
        {"lon": lon, "lat": lat, "elev": elevation}
        for lat, elevation in ((51.50077, 10.0), (51.50083, 20.0))
        for lon in (-0.12759, -0.12741)
    ]
    outline = Polygon([
        (-0.12754, 51.50074), (-0.12746, 51.50074),
        (-0.12746, 51.50086), (-0.12754, 51.50086),
    ])

    mesh = build_bridge_mesh(
        low, london_bbox(), dem, 10.0, scene.features,
        footprint_override=outline,
        render_defaults=MeshSettings(bridge_abutments=False),
        profile_features=[high],
    )

    assert mesh is not None
    # The high carrier must control its side of the common deck. Using only
    # the low carrier for the whole outline keeps every top vertex below 2 m.
    assert mesh.bounds[1][2] > 10.0


def test_bridge_clearance_profile_is_anchored_and_rises_over_crossing():
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "highway": "residential", "bridge": "yes",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {"highway": "primary"}}},
    ]}

    mesh, stats = build_full_mesh(
        london_bbox(), flat_dem, Scene.from_geojson(features), include_buildings=False
    )
    bridge_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (92, 92, 92, 255)
    ]
    bridge = mesh.submesh([bridge_faces], append=True, repair=False)

    assert stats["bridge_clearance_sources"] == {"road": 1}
    assert stats["bridge_clearance_constraints"] == 1
    assert stats["bridge_clearance_validation"]["checks"] == 1
    assert stats["bridge_clearance_validation"]["violations"] == 0
    assert stats["bridge_clearance_validation"]["minimum_achieved_m"] >= 4.5
    assert bridge.bounds[1][2] >= 4.9 - 1e-6
    # The 12.5 m bridge is too short to ramp down at 8 %: its free ends stay
    # 0.5 m below the crossing and abutments carry them to the ground.
    assert stats["bridge_abutment_meshes"] == 2
    assert bridge.bounds[0][2] == pytest.approx(0.0, abs=1e-6)
    assert bridge.is_watertight


def test_layer_order_between_tunnels_never_raises_the_upper_one():
    """Two crossing metro tunnels on layers -1/-2 stay underground."""
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "railway": "subway", "tunnel": "yes", "layer": "-1",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {
            "railway": "subway", "tunnel": "yes", "layer": "-2",
        }}},
    ]}

    _mesh, stats = build_full_mesh(
        london_bbox(), flat_dem, Scene.from_geojson(features), include_buildings=False,
    )

    assert stats["railway_bridge_meshes"] == 0


def test_mapped_bridge_outline_is_one_deck_for_multiple_carried_ways():
    outline = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12759, 51.50075], [-0.12741, 51.50075],
        [-0.12741, 51.50085], [-0.12759, 51.50085],
        [-0.12759, 51.50075],
    ]]}, "properties": {
        "semantic_family": "structure",
        "tags": {"man_made": "bridge"},
    }}
    carried_tags = [
        {"highway": "residential", "bridge": "yes", "layer": "1"},
        {"highway": "footway", "bridge": "yes", "layer": "1"},
        {"railway": "rail", "bridge": "yes", "layer": "1"},
    ]
    carried_ways = [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, latitude], [-0.12741, latitude],
        ]}, "properties": {"tags": tags}}
        for latitude, tags in zip(
            (51.50077, 51.50080, 51.50083), carried_tags
        )
    ]

    mesh, stats = build_full_mesh(
        london_bbox(),
        [{**point, "elev": 10.0} for point in london_dem()],
        make_scene(outline, *carried_ways),
        include_terrain=False,
        include_buildings=False,
    )

    bridge_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (92, 92, 92, 255)
    ]
    bridge = mesh.submesh([bridge_faces], append=True, repair=False)
    assert stats["bridge_meshes"] == 1
    assert stats["bridge_structure_meshes"] == 1
    assert stats["feature_decisions"]["rendered_bridges"] == 1
    assert stats["feature_decisions"]["source_bridge_structures"] == 1
    assert "unsupported_family" not in stats["feature_decisions"]["omitted"]
    assert bridge.is_watertight
    assert bridge.bounds[1][1] - bridge.bounds[0][1] == pytest.approx(
        london_bbox().height_m / 2.0, rel=0.03
    )


def test_partial_bridge_outline_keeps_uncovered_carrier_sections():
    outline = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12753, 51.50076], [-0.12747, 51.50076],
        [-0.12747, 51.50084], [-0.12753, 51.50084],
        [-0.12753, 51.50076],
    ]]}, "properties": {"tags": {"man_made": "bridge"}}}
    carried = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {
        "highway": "primary", "bridge": "yes", "layer": "1",
    }}}

    mesh, stats = build_full_mesh(
        london_bbox(), [{**point, "elev": 10.0} for point in london_dem()],
        make_scene(outline, carried), include_terrain=False,
        include_buildings=False,
    )

    bridge_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == tuple(PART_COLORS["bridge"])
    ]
    bridge = mesh.submesh([bridge_faces], append=True, repair=False)
    origin = ((london_bbox().west + london_bbox().east) / 2,
              (london_bbox().south + london_bbox().north) / 2)
    west_x = lonlat_to_m(-0.12759, 51.5008, origin)[0]
    east_x = lonlat_to_m(-0.12741, 51.5008, origin)[0]

    assert stats["bridge_structure_meshes"] == 1
    assert stats["bridge_meshes"] == 2
    assert bridge.bounds[0][0] == pytest.approx(west_x, abs=0.02)
    assert bridge.bounds[1][0] == pytest.approx(east_x, abs=0.02)


def test_railway_tunnel_has_a_specific_omission_reason():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": {
        "railway": "rail", "tunnel": "yes", "layer": "-1",
    }}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )

    assert stats["railway_meshes"] == 0
    assert stats["railway_bridge_meshes"] == 0
    assert stats["feature_decisions"]["omitted"]["railway_tunnel"] == 1


@pytest.mark.parametrize("transport", ["road", "railway"])
def test_contradictory_bridge_and_tunnel_tags_are_reported(transport):
    tags = {"bridge": "yes", "tunnel": "yes"}
    tags["highway" if transport == "road" else "railway"] = (
        "residential" if transport == "road" else "rail"
    )
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": tags}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )

    assert stats["bridge_meshes"] == 0
    assert stats["feature_decisions"]["source_vertical_conflicts"] == 1
    reason = (
        "road_vertical_conflict"
        if transport == "road"
        else "railway_vertical_conflict"
    )
    assert stats["feature_decisions"]["omitted"][reason] == 1


def test_tunnel_road_is_not_stamped_on_the_surface():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {
        "highway": "primary", "tunnel": "yes", "layer": "-1",
    }}}

    assert _surface_zones(
        london_bbox(), make_scene(feature)
    )["road"] is None
    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )
    assert stats["road_meshes"] == 0
    assert stats["bridge_meshes"] == 0
    assert stats["feature_decisions"]["omitted"]["road_tunnel"] == 1


def test_layer_alone_does_not_become_a_metric_road_height():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {
        "highway": "residential", "layer": "3",
    }}}

    assert _surface_zones(
        london_bbox(), make_scene(feature)
    )["road"] is not None
    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False,
    )
    assert stats["road_meshes"] == 1
    assert stats["bridge_meshes"] == 0


@pytest.mark.parametrize("tags, layer, stat, reason", [
    ({"highway": "residential"}, "include_roads", "bridge_meshes", "roads_disabled"),
    ({"railway": "rail"}, "include_railways", "railway_bridge_meshes", "railways_disabled"),
])
def test_disabling_a_transport_layer_also_disables_its_bridge_decks(tags, layer, stat, reason):
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {**tags, "bridge": "yes"}}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_terrain=False, include_buildings=False, **{layer: False},
    )

    assert mesh.is_empty
    assert stats[stat] == 0
    assert stats["feature_decisions"]["omitted"][reason] == 1
