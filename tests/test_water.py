"""Water: lakes, rivers, culverts, fords, water-edge structures, coast and sea."""
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from app.services.geo import BBoxMetrics, lonlat_to_m
from app.services.geo import _origin
from app.services.mesh import build_full_mesh
from app.services.parts import PART_COLORS
from app.services.structures import build_water_structure_mesh
from app.services.surfaces import _build_surface_meshes, _surface_zones
from app.services.terrain import _build_terrain_parts, condition_dem, condition_dem_to_water
from app.services.water import _condition_coastal_dem, _flat_water_components, _sea_inside_patch, _sea_reference_geometry
from app.services.scene import Scene
from tests.helpers import assert_separate_watertight_parts, interface_vertex_ratio, london_bbox, london_dem, make_scene, part
from app.render_profiles import MeshSettings


def test_water_can_be_disabled_independently_of_roads():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50082], [-0.12741, 51.50082],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50082],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_water=False
    )

    assert stats["road_meshes"] == 1
    assert stats["water_meshes"] == 0
    assert stats["feature_decisions"]["omitted"]["water_disabled"] == 1


def _water_top_z_values(mesh):
    values = set()
    for face_index, (color, normal) in enumerate(
        zip(mesh.visual.face_colors, mesh.face_normals)
    ):
        if tuple(color) != tuple(PART_COLORS["water"]) or normal[2] < 0.9:
            continue
        values.update(
            round(float(mesh.vertices[index][2]), 6)
            for index in mesh.faces[face_index]
        )
    return values


def test_still_water_is_flat_over_sloping_dem():
    features = {"features": [{
        "geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50071], [-0.12741, 51.50071],
            [-0.12741, 51.50089], [-0.12759, 51.50089],
            [-0.12759, 51.50071],
        ]]},
        "properties": {"tags": {"natural": "water", "water": "lake"}},
    }]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False
    )

    assert stats["water_meshes"] == 1
    assert len(_water_top_z_values(mesh)) == 1


def test_flat_water_is_carved_into_the_terrain_body():
    ring = [
        [-0.12756, 51.50075], [-0.12744, 51.50075],
        [-0.12744, 51.50085], [-0.12756, 51.50085],
        [-0.12756, 51.50075],
    ]
    features = {"features": [{
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"tags": {"natural": "water", "water": "lake"}},
    }]}

    parts = _build_terrain_parts(london_bbox(), london_dem(), Scene.from_geojson(features))
    terrain = parts["terrain"]
    water = parts["water"]
    baseline = _build_terrain_parts(
        london_bbox(), london_dem(), make_scene()
    )["terrain"]

    assert terrain.volume < baseline.volume
    assert len(terrain.split()) == 1
    assert max(terrain.vertices[:, 2]) > max(water.vertices[:, 2])
    assert terrain.is_watertight
    assert water.is_watertight
    water_top = max(water.vertices[:, 2])
    origin = ((london_bbox().west + london_bbox().east) / 2,
              (london_bbox().south + london_bbox().north) / 2)
    # Every shoreline corner occurs on the terrain cut at exactly the visible
    # flat-water elevation, even though the source DEM is coarse and sloped.
    for lon, lat in ring[:-1]:
        x, y = lonlat_to_m(lon, lat, origin)
        shoreline_z = {
            round(float(vertex[2]), 6)
            for vertex in terrain.vertices
            if abs(vertex[0] - x) < 1e-4 and abs(vertex[1] - y) < 1e-4
        }
        assert round(float(water_top), 6) in shoreline_z

    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    fused, _stats = build_full_mesh(
        london_bbox(), flat_dem, Scene.from_geojson(features),
        include_buildings=False,
        surface_depth_mode="fixed",
        surface_depth_m=2.0,
    )
    assert fused.is_watertight
    assert_separate_watertight_parts(fused, {"terrain", "water"})


def test_flowing_water_retains_a_longitudinal_profile():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"waterway": "stream", "width": "2 m"}},
    }]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False
    )

    assert stats["water_meshes"] == 1
    assert len(_water_top_z_values(mesh)) > 1


def test_flowing_water_remains_an_adjacent_solid_to_terrain():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"waterway": "stream", "width": "2 m"}},
    }]}

    parts = _build_terrain_parts(london_bbox(), london_dem(), Scene.from_geojson(features))

    assert parts["terrain"].is_watertight
    assert parts["water"].is_watertight
    mesh, _stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False
    )
    assert mesh.is_watertight
    assert_separate_watertight_parts(mesh, {"terrain", "water"})
    assert interface_vertex_ratio(mesh, "water") >= 0.8


def test_fixed_depth_water_structure_uses_the_terrain_solid():
    dem = london_dem()
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {"man_made": "breakwater"}}}

    mesh = build_water_structure_mesh(
        feature,
        london_bbox(),
        dem,
        min(point["elev"] for point in dem),
        relief_floor=-1.05,
        surface_depth_mode="fixed",
        surface_depth_m=2.0,
    )
    assert mesh is not None
    assert mesh.is_watertight
    assert "terrain_underlay" not in mesh.metadata

    flat_dem = [{**point, "elev": 10.0} for point in dem]
    combined, _stats = build_full_mesh(
        london_bbox(), flat_dem, make_scene(feature),
        include_buildings=False,
        surface_depth_mode="fixed",
        surface_depth_m=2.0,
    )
    assert combined.is_watertight
    assert_separate_watertight_parts(combined, {"terrain", "structure"})


def test_tunnelled_waterway_is_not_a_surface_zone():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {
            "waterway": "stream", "tunnel": "culvert",
        }},
    }]}

    assert _surface_zones(london_bbox(), Scene.from_geojson(features))["water"] is None


def test_culvert_stays_below_road():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50074], [-0.1275, 51.50086],
        ]}, "properties": {"tags": {
            "waterway": "stream", "tunnel": "culvert",
        }}},
    ]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
    )

    assert stats["water_meshes"] == 0
    assert stats["road_meshes"] == 1
    assert stats["feature_decisions"]["source_culverts"] == 1
    assert mesh.is_watertight


def test_ford_is_reported_as_same_level_road_water_topology():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {
            "highway": "track", "ford": "yes",
        }}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]}, "properties": {"tags": {"waterway": "stream"}}},
    ]}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
    )

    assert stats["feature_decisions"]["source_fords"] == 1
    assert stats["water_meshes"] == 1


def test_underground_water_polygon_is_not_a_surface_zone():
    features = {"features": [{
        "geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50072], [-0.12741, 51.50072],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50072],
        ]]},
        "properties": {"tags": {
            "natural": "water", "location": "underground",
        }},
    }]}

    assert _surface_zones(london_bbox(), Scene.from_geojson(features))["water"] is None


@pytest.mark.parametrize("man_made", [
    "pier", "breakwater", "jetty", "groyne", "dyke",
])
def test_water_edge_structures_are_one_metre_above_local_water_by_default(
    man_made,
):
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {"man_made": man_made}}}
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]

    mesh, stats = build_full_mesh(
        london_bbox(), flat_dem, make_scene(feature),
        include_terrain=False, include_buildings=False,
    )

    structure_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (80, 126, 117, 255)
    ]
    structure = mesh.submesh([structure_faces], append=True, repair=False)
    assert stats["water_structure_meshes"] == 1
    assert stats["feature_decisions"]["rendered_water_structures"] == 1
    assert "unsupported_family" not in stats["feature_decisions"]["omitted"]
    assert structure.bounds[0][2] == pytest.approx(0.0)
    assert structure.bounds[1][2] == pytest.approx(1.0)
    assert structure.is_watertight


def test_water_edge_structure_prefers_explicit_height():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {
        "man_made": "breakwater", "height": "3 m",
    }}}

    mesh, _stats = build_full_mesh(
        london_bbox(), [{**point, "elev": 10.0} for point in london_dem()],
        make_scene(feature), include_terrain=False, include_buildings=False,
    )
    structure_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (80, 126, 117, 255)
    ]
    structure = mesh.submesh([structure_faces], append=True, repair=False)
    assert structure.bounds[1][2] == pytest.approx(3.0)


def test_water_edge_structure_uses_mapped_water_level_and_shared_base():
    water = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12759, 51.50075], [-0.12741, 51.50075],
        [-0.12741, 51.50085], [-0.12759, 51.50085],
        [-0.12759, 51.50075],
    ]]}, "properties": {"tags": {"natural": "water"}}}
    structure = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12755, 51.5008], [-0.12745, 51.5008],
    ]}, "properties": {"tags": {"man_made": "breakwater"}}}
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]

    mesh, stats = build_full_mesh(
        london_bbox(), flat_dem, make_scene(water, structure),
        include_terrain=True, include_buildings=False,
    )

    structure_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (80, 126, 117, 255)
    ]
    result = mesh.submesh([structure_faces], append=True, repair=False)
    water_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (55, 145, 205, 255)
    ]
    rendered_water = mesh.submesh(
        [water_faces], append=True, repair=False
    )
    assert stats["water_structure_meshes"] == 1
    assert result.bounds[0][2] == pytest.approx(-1.0)
    assert result.bounds[1][2] == pytest.approx(0.0)
    assert (
        result.bounds[1][2] - rendered_water.bounds[1][2]
        == pytest.approx(1.0)
    )
    assert mesh.is_watertight
    assert_separate_watertight_parts(
        mesh, {"terrain", "water", "structure"}
    )


def test_water_edge_structure_owns_its_surface_footprint():
    water = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12759, 51.50075], [-0.12741, 51.50075],
        [-0.12741, 51.50085], [-0.12759, 51.50085],
        [-0.12759, 51.50075],
    ]]}, "properties": {"tags": {"natural": "water"}}}
    structure = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12755, 51.5008], [-0.12745, 51.5008],
    ]}, "properties": {"tags": {"man_made": "breakwater"}}}

    zones = _surface_zones(
        london_bbox(), make_scene(water, structure)
    )

    assert zones["water_structure"].area > 0
    assert zones["water"].intersection(
        zones["water_structure"]
    ).area == pytest.approx(0.0, abs=1e-18)
    # The original water footprint remains available only as an elevation
    # reference, so the structure can sit exactly 1 m above the visible water.
    assert zones["water_support"].intersection(
        zones["water_structure"]
    ).area > 0


def test_water_edge_structure_is_omitted_with_other_man_made_features():
    water = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12759, 51.50075], [-0.12741, 51.50075],
        [-0.12741, 51.50085], [-0.12759, 51.50085],
        [-0.12759, 51.50075],
    ]]}, "properties": {"tags": {"natural": "water"}}}
    structure = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12755, 51.5008], [-0.12745, 51.5008],
    ]}, "properties": {"tags": {"man_made": "breakwater"}}}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(water, structure),
        include_buildings=False, include_roads=False,
        include_railways=False, include_walls=False,
        include_structures=False,
    )

    assert stats["building_meshes"] == 0
    assert stats["road_meshes"] == 0
    assert stats["railway_meshes"] == 0
    assert stats["wall_meshes"] == 0
    assert stats["water_structure_meshes"] == 0
    assert stats["water_meshes"] == 1
    assert stats["feature_decisions"]["omitted"]["structures_disabled"] == 1
    assert mesh.is_watertight


def test_water_edge_structure_shares_scaled_terrain_base():
    structure = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {"man_made": "breakwater"}}}
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]

    mesh, stats = build_full_mesh(
        london_bbox(), flat_dem, make_scene(structure),
        scale=2.0, include_buildings=False,
    )

    assert stats["water_structure_meshes"] == 1
    assert mesh.bounds[0][2] == pytest.approx(-14.0)


def test_water_subclasses_can_be_filtered_independently():
    features = {"features": [
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50082], [-0.12751, 51.50082],
            [-0.12751, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50082],
        ]]}, "properties": {"tags": {"natural": "water"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12749, 51.50072], [-0.12741, 51.50078],
        ]}, "properties": {"tags": {"waterway": "river"}}},
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.5006], [-0.1275, 51.5010],
        ]}, "properties": {"tags": {"natural": "coastline"}}},
    ]}

    no_lakes = _surface_zones(london_bbox(), Scene.from_geojson(features), include_lakes=False)
    no_rivers = _surface_zones(london_bbox(), Scene.from_geojson(features), include_rivers=False)
    no_sea = _surface_zones(london_bbox(), Scene.from_geojson(features), include_sea=False)

    assert no_lakes["still_water"] is None
    assert no_lakes["flowing_water"] is not None
    assert no_rivers["still_water"] is not None
    assert no_rivers["flowing_water"] is None
    assert no_sea["sea"] is None
    assert no_sea["still_water"] is not None
    assert no_sea["flowing_water"] is not None


def test_coastline_marks_its_right_hand_side_as_sea():
    bbox = london_bbox()
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    # South-to-north coastline: west/left is land, east/right is sea.
    features = {"features": [{
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.5006], [-0.1275, 51.5010],
        ]},
        "properties": {"tags": {"natural": "coastline"}},
    }]}
    mesh, stats = build_full_mesh(
        bbox, flat_dem, Scene.from_geojson(features), include_buildings=False
    )

    assert stats["water_meshes"] == 1
    water_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (55, 145, 205, 255)
    ]
    sea = mesh.submesh([water_faces], append=True, repair=False)
    assert sea.bounds[0][0] == pytest.approx(0.0, abs=1e-5)
    assert sea.bounds[1][0] == pytest.approx(bbox.width_m / 2, rel=1e-3)
    assert any(float(z) == pytest.approx(-1.0) for z in sea.vertices[:, 2])


def _broken_coast(gap_lat):
    """A ~2 km patch split by a northbound coast with a gap at its middle."""
    patch = box(0.0, 51.0, 0.03, 51.02)
    south = LineString([(0.015, 50.99), (0.015, 51.01 - gap_lat / 2)])
    north = LineString([(0.015, 51.01 + gap_lat / 2), (0.015, 51.03)])
    return patch, [south, north]


def test_a_small_gap_in_the_coastline_is_bridged():
    patch, coast = _broken_coast(0.001)  # ~110 m

    sea = _sea_inside_patch(patch, coast)

    assert sea is not None
    assert sea.area == pytest.approx(patch.area / 2, rel=1e-6)
    assert sea.centroid.x > 0.015  # east, right of the northbound coast


def test_a_wide_gap_in_the_coastline_is_reported(caplog):
    patch, coast = _broken_coast(0.01)  # ~1.1 km

    with caplog.at_level("WARNING", logger="app.services.mesh"):
        _sea_inside_patch(patch, coast)

    assert "2 open end(s) inside the patch" in caplog.text


def test_nearby_coastline_can_classify_an_entire_sea_crop():
    bbox = london_bbox()
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    # The north-going coastline lies just west of the patch, placing the
    # complete crop on its water/right side.
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [bbox.west - 0.0001, bbox.south - 0.001],
            [bbox.west - 0.0001, bbox.north + 0.001],
        ]},
        "properties": {"tags": {"natural": "coastline"}},
    }]}
    mesh, stats = build_full_mesh(
        bbox, flat_dem, Scene.from_geojson(features), include_buildings=False
    )

    # Fixed-depth sea remains seated on the terrain layer below its bottom.
    assert stats["terrain_triangles"] > 0
    assert stats["water_meshes"] == 1
    assert {
        tuple(color) for color in mesh.visual.face_colors
    } == {tuple(PART_COLORS["terrain"]), tuple(PART_COLORS["water"])}


def _coastal_patch(land, sea, *, ring=False):
    """Return a ~300 m patch with a DEM and a coastline.

    ``land(t)`` and ``sea(t)`` give elevations by west-to-east fraction ``t``;
    the straight coast has land on its west and sea on its east, or is a
    closed island ring when ``ring`` is set.
    """

    bbox = BBoxMetrics.from_bbox(-0.128, 51.499, -0.124, 51.502)
    n = 9
    coast_t = 0.5
    dem = []
    for i in range(n):
        for j in range(n):
            t = j / (n - 1)
            u = i / (n - 1)
            on_land = (
                (0.25 < t < 0.75 and 0.25 < u < 0.75) if ring else t < coast_t
            )
            dem.append({
                "lat": bbox.south + u * (bbox.north - bbox.south),
                "lon": bbox.west + t * (bbox.east - bbox.west),
                "elev": float(land(t) if on_land else sea(t)),
            })
    width, height = bbox.east - bbox.west, bbox.north - bbox.south
    if ring:
        corners = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
        coordinates = [
            [bbox.west + x * width, bbox.south + y * height]
            for x, y in corners + corners[:1]
        ]
    else:
        coordinates = [
            [bbox.west + coast_t * width, bbox.south - 0.0005],
            [bbox.west + coast_t * width, bbox.north + 0.0005],
        ]
    features = {"features": [{
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coordinates},
        "properties": {"tags": {"natural": "coastline"}},
    }]}
    return bbox, dem, features


@pytest.mark.parametrize("case", ["beach", "cliff", "low_harbour", "island"])
def test_sea_is_flat_at_the_datum_whatever_the_dem_says(case):
    land, sea, ring = {
        # Deep seabed whose median is far from sea level.
        "beach": (lambda t: 3 + 20 * t, lambda t: -5.0, False),
        "cliff": (lambda t: 80.0, lambda t: -60.0, False),
        # Sea cells above the datum next to land that dips below it.
        "low_harbour": (lambda t: 2.0 if t < 0.2 else -1.0, lambda t: 4.0, False),
        # Coarse DEM cells beside cliffs read as high ground inside the sea.
        "island": (lambda t: 30.0, lambda t: 150.0, True),
    }[case]
    bbox, dem, features = _coastal_patch(land, sea, ring=ring)
    mesh, stats = build_full_mesh(
        bbox, dem, Scene.from_geojson(features), include_buildings=False, include_roads=False,
    )

    assert stats["coast"]["sea_datum_m"] == 0.0
    assert stats["coast"]["sea_samples_set_to_datum"] > 0
    # Z origin is the datum, so the recessed sea surface is one recess below
    # zero rather than at a statistic of the seabed.
    assert part(mesh, "water").vertices[:, 2].max() == pytest.approx(-1.0)
    # The base sits one surface depth below the sea, not at the seabed.
    assert mesh.bounds[0][2] >= -8.0


def test_coastal_conditioning_raises_nearby_low_land_but_not_inland_relief():
    bbox, dem, features = _coastal_patch(
        lambda t: -2.0 if t < 0.2 else -1.0, lambda t: -8.0
    )
    sea = _sea_reference_geometry(bbox, Scene.from_geojson(features))
    conditioned, report = _condition_coastal_dem(bbox, dem, sea, 0.0, 100.0)

    by_lon = {}
    for point in conditioned:
        by_lon.setdefault(round(point["lon"], 9), set()).add(point["elev"])
    west_lon = round(bbox.west, 9)
    east_lon = round(bbox.east, 9)
    # Far inland (more than the adjustment distance from the sea) is kept.
    assert by_lon[west_lon] == {-2.0}
    # Land beside the shore is lifted to the datum and the seabed is flattened.
    assert by_lon[round(bbox.west + 0.375 * (bbox.east - bbox.west), 9)] == {0.0}
    assert by_lon[east_lon] == {0.0}
    assert report["land_samples_raised"] > 0
    assert report["bathymetry_samples_excluded"] > 0
    assert "coastal_land_below_sea_datum" in report["reasons"]
    assert report["max_land_raise_m"] == pytest.approx(1.0)


def test_sea_datum_offset_and_adjustment_distance_follow_the_profile():
    bbox, dem, features = _coastal_patch(lambda t: -1.0, lambda t: -30.0)
    _mesh, stats = build_full_mesh(
        bbox, dem, Scene.from_geojson(features), include_buildings=False, include_roads=False,
        render_defaults=MeshSettings(sea_level_offset_m=2.5, coast_adjust_distance_m=0),
    )

    assert stats["coast"]["sea_datum_m"] == 2.5
    assert stats["coast"]["land_samples_raised"] == 0


def test_every_sea_component_shares_the_datum_and_lakes_keep_theirs():
    sea = unary_union([box(0, 0, 1, 1), box(2, 0, 3, 1)])
    lake = box(5, 0, 6, 1)
    dem = [
        {"lon": 0.5, "lat": 0.5, "elev": -40.0},
        {"lon": 2.5, "lat": 0.5, "elev": 4.0},
        {"lon": 5.5, "lat": 0.5, "elev": 120.0},
    ]
    levels = _flat_water_components(unary_union([sea, lake]), dem, sea, 0.0)

    assert sorted((polygon.bounds[0], level) for polygon, level in levels) == [
        (0.0, 0.0), (2.0, 0.0), (5.0, 120.0),
    ]


def test_sea_conditioning_is_skipped_without_sea():
    bbox, dem, features = _coastal_patch(lambda t: 5.0, lambda t: -9.0)
    _mesh, stats = build_full_mesh(
        bbox, dem, Scene.from_geojson(features), include_sea=False, include_buildings=False,
        include_roads=False,
    )

    assert "coast" not in stats


def test_coastal_bank_eases_into_the_sea_and_regains_relief_inland():
    bbox, dem, features = _coastal_patch(lambda t: 30.0, lambda t: -9.0)
    sea = _sea_reference_geometry(bbox, Scene.from_geojson(features))

    def land_by_lon(blend_m):
        conditioned, report = _condition_coastal_dem(
            bbox, dem, sea, 0.0, 0.0, blend_m
        )
        by_lon = {}
        for point in conditioned:
            by_lon[round(point["lon"], 9)] = point["elev"]
        return [by_lon[key] for key in sorted(by_lon)][:4], report

    eased, report = land_by_lon(100.0)
    # West to the coast: far inland keeps its relief and the bank only ever
    # descends towards the sea, never stepping down in one cell.
    assert eased[0] == 30.0
    assert eased == sorted(eased, reverse=True)
    assert eased[-1] < 30.0
    assert report["bank_samples_blended"] > 0
    assert report["max_bank_lowering_m"] > 0
    assert "coastal_bank_blended" in report["reasons"]

    unblended, report = land_by_lon(0.0)
    assert unblended == [30.0] * 4
    assert report["bank_samples_blended"] == 0


def test_lake_bathymetry_does_not_set_the_z_origin():
    bbox = london_bbox()
    lake = [
        [-0.12759, 51.50071], [-0.12741, 51.50071],
        [-0.12741, 51.50089], [-0.12759, 51.50089], [-0.12759, 51.50071],
    ]
    features = {"features": [{
        "geometry": {"type": "Polygon", "coordinates": [lake]},
        "properties": {"tags": {"natural": "water", "water": "lake"}},
    }]}
    dem = []
    for i in range(9):
        for j in range(9):
            centre = 3 <= i <= 5 and 3 <= j <= 5
            dem.append({
                "lat": bbox.south + i / 8 * (bbox.north - bbox.south),
                "lon": bbox.west + j / 8 * (bbox.east - bbox.west),
                "elev": -40.0 if centre else 10.0,
            })

    mesh, stats = build_full_mesh(
        bbox, dem, Scene.from_geojson(features), include_buildings=False, include_roads=False,
    )

    assert stats["lakes"]["lakes_conditioned"] == 1
    assert stats["lakes"]["bathymetry_samples_excluded"] == 9
    assert stats["lakes"]["max_raise_m"] == pytest.approx(50.0)
    # The deep centre does not lower the base to the lake bed.
    assert mesh.bounds[0][2] >= -8.0


def test_river_reaching_the_sea_takes_the_sea_surface_at_the_mouth():
    bbox, dem, coast = _coastal_patch(lambda t: 20.0, lambda t: -9.0)
    mid_lat = (bbox.south + bbox.north) / 2
    coast_lon = bbox.west + 0.5 * (bbox.east - bbox.west)
    features = {"features": [
        *coast["features"],
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [
                [bbox.west, mid_lat], [coast_lon + 0.0001, mid_lat],
            ]},
            "properties": {"tags": {"waterway": "river", "width": "10"}},
        },
    ]}
    scene = Scene.from_geojson(features)
    dem, _stats, defaults = condition_dem_to_water(bbox, dem, scene, MeshSettings())
    meshes = _build_surface_meshes(
        bbox, dem, scene, render_defaults=defaults,
        preserve_water_categories=True,
    )
    coast_x = lonlat_to_m(coast_lon, mid_lat, _origin(bbox))[0]

    def top_z_at(mesh, x):
        near = mesh.vertices[abs(mesh.vertices[:, 0] - x) < 1e-3]
        # Every surface vertex at the mouth, not the closed underside.
        return near[near[:, 2] > -2.5][:, 2].min()

    sea_top = meshes["water_flat"].vertices[:, 2].max()
    river = meshes["water_flow"]
    assert top_z_at(river, coast_x) == pytest.approx(sea_top)
    # Upstream the river returns to its own recessed level, above the sea.
    assert river.vertices[:, 2].max() > sea_top + 0.5


def test_building_over_a_deep_seabed_stands_on_the_sea_not_the_seabed():
    # A platform in a reef lagoon: the DEM reads the deep seabed under it.
    bbox, dem, features = _coastal_patch(lambda t: 3.0, lambda t: -400.0)
    width, height = bbox.east - bbox.west, bbox.north - bbox.south
    corners = [(0.78, 0.4), (0.86, 0.4), (0.86, 0.6), (0.78, 0.6), (0.78, 0.4)]
    features["features"].append({
        "type": "Feature", "id": "way/1",
        "geometry": {"type": "Polygon", "coordinates": [[
            [bbox.west + x * width, bbox.south + y * height] for x, y in corners
        ]]},
        "properties": {"id": "way/1", "tags": {"building": "yes", "height": "6"}},
    })
    scene = Scene.from_geojson(features)

    _dem, stats, plan, _defaults = condition_dem(bbox, dem, scene)
    assert [pad.datum_m for pad in plan.pads] == [pytest.approx(0.0, abs=0.01)]
    assert stats["building_pads"]["below_final_ground"] == {"pads": 0, "max_m": 0.0}
    assert stats["coast"]["bathymetry_samples_excluded"] > 0

    mesh, stats = build_full_mesh(bbox, dem, scene, include_roads=False)
    building = part(mesh, "building")
    assert len(building.faces)
    # The building rises from the sea surface; the base is not 400 m deep.
    assert building.vertices[:, 2].max() > 0.0
    assert mesh.bounds[0][2] >= -8.0
    assert stats["building_pads"]["below_final_ground"]["pads"] == 0
