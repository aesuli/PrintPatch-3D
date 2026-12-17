"""Roads, parking, airport ways, sidewalks and crossings as ground surfaces."""
import math

import pytest
from shapely.geometry import box, LineString, Point, Polygon
from shapely.ops import unary_union

from app.services.geo import BBoxMetrics
from app.services.features import _road_width_m
from app.services.mesh import build_full_mesh
from app.services.surfaces import _apply_surface_depressions, _surface_zones
from app.services.terrain import _build_terrain_parts
from app.services.transport import _road_surface_geometry
from app.services.scene import Scene
from tests.helpers import london_bbox, london_dem, make_scene
from app.render_profiles import MeshSettings


def test_surface_depressions_lower_roads_and_water():
    dem = [
        {"lat": 51.5008, "lon": -0.1275, "elev": 20.0},
        {"lat": 51.5008, "lon": -0.1274, "elev": 20.0},
        {"lat": 51.5010, "lon": -0.1275, "elev": 20.0},
    ]
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12755, 51.5008], [-0.12735, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12755, 51.50095], [-0.12735, 51.50095],
            [-0.12735, 51.50105], [-0.12755, 51.50105],
            [-0.12755, 51.50095],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}

    adjusted = _apply_surface_depressions(dem, Scene.from_geojson(features))

    assert adjusted[0]["elev"] == 19.5
    assert adjusted[1]["elev"] == 19.5
    assert adjusted[2]["elev"] == 19.0


def test_road_width_and_parking_area_are_surface_zones():
    bbox = london_bbox()
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.1275, bbox.south], [-0.1275, bbox.north],
        ]}, "properties": {"tags": {"highway": "residential", "width": "10 m"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50072], [-0.12755, 51.50072],
            [-0.12755, 51.50076], [-0.12759, 51.50076],
            [-0.12759, 51.50072],
        ]]}, "properties": {"tags": {"amenity": "parking"}}},
    ]}

    road = _surface_zones(bbox, Scene.from_geojson(features))["road"]

    assert road is not None
    assert road.covers(Point(-0.12757, 51.50074))
    assert road.bounds[2] - road.bounds[0] >= 9.5 / 111_320.0


@pytest.mark.parametrize(
    ("aeroway", "expected_width"),
    [("runway", 45.0), ("taxiway", 18.0), ("airstrip", 30.0)],
)
def test_linear_aeroways_are_rendered_with_transport_widths(
    aeroway, expected_width,
):
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.1275, 51.50071], [-0.1275, 51.50089],
    ]}, "properties": {"tags": {"aeroway": aeroway}}}

    road = _surface_zones(london_bbox(), make_scene(feature))["road"]

    assert road is not None
    assert _road_width_m(feature["properties"]["tags"]) == expected_width


def test_aeroway_apron_polygon_keeps_its_mapped_footprint():
    ring = [
        [-0.12756, 51.50074], [-0.12744, 51.50074],
        [-0.12744, 51.50086], [-0.12756, 51.50086],
        [-0.12756, 51.50074],
    ]
    feature = {"geometry": {"type": "Polygon", "coordinates": [ring]},
               "properties": {"tags": {"aeroway": "apron"}}}

    road = _surface_zones(london_bbox(), make_scene(feature))["road"]

    assert road is not None
    assert road.covers(Point(-0.1275, 51.5008))


def test_active_travel_bridge_is_not_cut_into_terrain():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12759, 51.5008], [-0.12741, 51.5008],
    ]}, "properties": {"tags": {
        "highway": "footway", "bridge": "yes", "layer": "1",
    }}}

    zones = _surface_zones(london_bbox(), make_scene(feature))

    assert zones["sidewalk"] is None


def test_active_travel_route_touching_parking_preserves_terrain_solid():
    """A point contact between surface classes must not weld terrain shells."""
    bbox = BBoxMetrics.from_bbox(
        10.421363088791281,
        43.393458921016446,
        10.431101370855629,
        43.39811021227598,
        "med",
    )
    lons = [bbox.west, (bbox.west + bbox.east) / 2, bbox.east]
    lats = [bbox.south, (bbox.south + bbox.north) / 2, bbox.north]
    dem = [
        {"lon": lon, "lat": lat, "elev": 10.0}
        for lat in lats
        for lon in lons
    ]
    features = {"features": [
        {
            "geometry": {"type": "Polygon", "coordinates": [[
                [10.4268575, 43.3952240],
                [10.4262433, 43.3950783],
                [10.4269246, 43.3936009],
                [10.4275321, 43.3937539],
                [10.4268575, 43.3952240],
            ]]},
            "properties": {"tags": {
                "access": "destination",
                "amenity": "parking",
                "parking": "surface",
            }},
        },
        {
            "geometry": {"type": "LineString", "coordinates": [
                [10.4266560, 43.3956899],
                [10.4268617, 43.3952330],
                [10.4267293, 43.3951987],
                [10.4267011, 43.3951919],
                [10.4262502, 43.3950864],
                [10.4261276, 43.3953538],
            ]},
            "properties": {"tags": {
                "highway": "footway",
                "surface": "cement",
            }},
        },
    ]}

    parts = _build_terrain_parts(
        bbox,
        dem,
        Scene.from_geojson(features),
        include_water=False,
        include_railways=False,
        include_structures=False,
    )

    assert {"terrain", "road", "sidewalk"} <= parts.keys()
    assert parts["terrain"].is_watertight
    assert parts["road"].is_watertight
    assert parts["sidewalk"].is_watertight
    assert parts["terrain"].volume > bbox.area_m2
    assert parts["terrain"].bounds[1][0] - parts["terrain"].bounds[0][0] == pytest.approx(
        bbox.width_m, rel=1e-5
    )
    assert parts["terrain"].bounds[1][1] - parts["terrain"].bounds[0][1] == pytest.approx(
        bbox.height_m, rel=1e-5
    )


def test_crossings_are_not_rendered_and_leave_the_carriageway_whole():
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12750, 51.50076], [-0.12750, 51.50088],
    ]}, "properties": {"tags": {"highway": "residential"}}}
    crossing = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.5008], [-0.12742, 51.5008],
    ]}, "properties": {"tags": {"highway": "footway", "footway": "crossing"}}}
    marked_crossing = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50082], [-0.12742, 51.50082],
    ]}, "properties": {"tags": {"highway": "crossing"}}}
    features = {"features": [road, crossing, marked_crossing]}

    zones = _surface_zones(london_bbox(), Scene.from_geojson(features))
    assert zones["road"].covers(Point(-0.12750, 51.50080))
    assert zones.get("sidewalk") is None or zones["sidewalk"].is_empty

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_terrain=False,
    )
    assert stats["road_meshes"] == 1
    assert stats["sidewalk_meshes"] == 0
    assert stats["feature_decisions"]["source_sidewalks"] == 0
    assert stats["feature_decisions"]["omitted"]["crossing"] == 2


def test_tagged_and_mapped_sidewalks_are_disjoint_from_carriageway():
    bbox = london_bbox()
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12750, bbox.south], [-0.12750, bbox.north],
    ]}, "properties": {"tags": {"highway": "residential", "sidewalk": "both"}}}
    mapped = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12744, bbox.south], [-0.12744, bbox.north],
    ]}, "properties": {"tags": {"highway": "footway", "footway": "sidewalk"}}}

    zones = _surface_zones(bbox, make_scene(road, mapped))

    assert zones["road"] is not None
    assert zones["sidewalk"] is not None
    assert zones["road"].intersection(zones["sidewalk"]).area < 1e-20
    assert zones["sidewalk"].area > 0


def test_sidewalk_profile_can_disable_active_travel_surfaces():
    feature = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50084], [-0.12742, 51.50084],
    ]}, "properties": {"tags": {"highway": "footway", "footway": "sidewalk"}}}

    zones = _surface_zones(
        london_bbox(), make_scene(feature), render_defaults=MeshSettings(sidewalks="off")
    )

    assert zones["sidewalk"] is None


def test_one_sided_sidewalk_uses_the_osm_way_direction():
    bbox = london_bbox()
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "residential", "sidewalk": "left"}}}

    sidewalk = _surface_zones(bbox, make_scene(road))["sidewalk"]

    assert sidewalk.covers(Point(-0.12750, 51.50084))
    assert not sidewalk.covers(Point(-0.12750, 51.50076))


def test_one_sided_sidewalk_follows_a_bent_osm_way():
    bbox = london_bbox()
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50076], [-0.12750, 51.50076], [-0.12750, 51.50084],
    ]}, "properties": {"tags": {"highway": "residential", "sidewalk": "left"}}}

    sidewalk = _surface_zones(bbox, make_scene(road))["sidewalk"]

    # The second segment travels north, so its OSM-left side is west: the
    # band follows the bend instead of only the straight first segment.
    assert sidewalk is not None
    assert sidewalk.covers(Point(-0.12754, 51.50080))
    assert not sidewalk.covers(Point(-0.12746, 51.50080))


def test_infer_all_adds_sidewalks_without_an_osm_sidewalk_tag():
    bbox = london_bbox()
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "residential"}}}

    zones = _surface_zones(
        bbox, make_scene(road), render_defaults=MeshSettings(sidewalks="infer_all")
    )

    assert zones["sidewalk"] is not None
    assert zones["sidewalk"].intersection(zones["road"]).area < 1e-20


def test_shared_endpoint_active_travel_ways_join_without_inventing_a_crossing():
    bbox = london_bbox()
    east_west = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12750, 51.50080],
    ]}, "properties": {"tags": {"highway": "footway"}}}
    north_south = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12750, 51.50080], [-0.12750, 51.50088],
    ]}, "properties": {"tags": {"highway": "footway"}}}

    sidewalk = _surface_zones(bbox, make_scene(east_west, north_south))["sidewalk"]

    assert len(getattr(sidewalk, "geoms", [sidewalk])) == 1
    assert sidewalk.covers(Point(-0.12750, 51.50080))


def test_steps_policy_can_omit_steps_and_records_the_reason():
    steps = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "steps"}}}

    zones = _surface_zones(
        london_bbox(), make_scene(steps), render_defaults=MeshSettings(steps="omit")
    )
    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(steps), include_terrain=False,
        render_defaults=MeshSettings(steps="omit"),
    )

    assert zones["sidewalk"] is None
    assert stats["feature_decisions"]["source_steps"] == 1
    assert stats["feature_decisions"]["omitted"]["steps_policy_omit"] == 1


def test_sidewalk_band_diagnostics_report_inferred_and_policy_omitted_bands():
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "residential", "sidewalk": "both"}}}

    _mesh, inferred = build_full_mesh(
        london_bbox(), london_dem(), make_scene(road), include_terrain=False,
    )
    _mesh, omitted = build_full_mesh(
        london_bbox(), london_dem(), make_scene(road), include_terrain=False,
        render_defaults=MeshSettings(sidewalks="osm_only"),
    )

    assert inferred["feature_decisions"]["inferred_sidewalk_bands"] == 2
    assert inferred["feature_decisions"]["omitted_sidewalk_bands"] == 0
    assert omitted["feature_decisions"]["omitted_sidewalk_bands"] == 2
    assert omitted["feature_decisions"]["omitted"]["sidewalk_inference_policy"] == 2


def test_mapped_driveway_cuts_an_inferred_sidewalk_band():
    bbox = london_bbox()
    street = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "residential", "sidewalk": "both"}}}
    driveway = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12750, 51.50080], [-0.12750, 51.50089],
    ]}, "properties": {"tags": {"highway": "service", "service": "driveway"}}}

    zones = _surface_zones(bbox, make_scene(street, driveway))

    # Road precedence creates an explicit usable driveway cut rather than two
    # overlapping semantic solids at the mapped connection.
    assert zones["road"].covers(Point(-0.12750, 51.500835))
    assert not zones["sidewalk"].covers(Point(-0.12750, 51.500835))


def test_mapped_pedestrian_plaza_owns_its_footprint_over_buffered_road():
    bbox = london_bbox()
    road = {"geometry": {"type": "LineString", "coordinates": [
        [-0.12758, 51.50080], [-0.12742, 51.50080],
    ]}, "properties": {"tags": {"highway": "residential", "width": "10 m"}}}
    plaza = {"geometry": {"type": "Polygon", "coordinates": [[
        [-0.12753, 51.50077], [-0.12747, 51.50077],
        [-0.12747, 51.50083], [-0.12753, 51.50083],
        [-0.12753, 51.50077],
    ]]}, "properties": {"tags": {"highway": "pedestrian", "area": "yes"}}}

    zones = _surface_zones(bbox, make_scene(road, plaza))

    assert zones["sidewalk"].covers(Point(-0.12750, 51.50080))
    assert not zones["road"].covers(Point(-0.12750, 51.50080))
    assert zones["road"].intersection(zones["sidewalk"]).area < 1e-20


def test_underground_parking_is_not_a_surface_zone():
    parking = {"features": [{
        "geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50072], [-0.12755, 51.50072],
            [-0.12755, 51.50076], [-0.12759, 51.50076],
            [-0.12759, 51.50072],
        ]]},
        "properties": {"tags": {
            "amenity": "parking", "parking": "underground",
        }},
    }]}

    assert _surface_zones(london_bbox(), Scene.from_geojson(parking))["road"] is None


def test_road_width_change_tapers_to_connected_node_width():
    latitude = 51.5008
    metres_per_lon = 111_320.0 * math.cos(math.radians(latitude))
    node_lon = -0.1275
    line = LineString([
        (node_lon, latitude),
        (node_lon + 30.0 / metres_per_lon, latitude),
    ])
    node_key = (round(node_lon, 10), round(latitude, 10))
    footprint = _road_surface_geometry(
        line,
        {"highway": "service", "width": "4"},
        node_widths_m={node_key: 8.0},
    )

    def width_at(distance_m):
        longitude = node_lon + distance_m / metres_per_lon
        section = footprint.intersection(LineString([
            (longitude, latitude - 0.0001),
            (longitude, latitude + 0.0001),
        ]))
        return (section.bounds[3] - section.bounds[1]) * 111_320.0

    # 5 m of road per metre of width change: 8 m to 4 m over 20 m.
    assert width_at(0.0) == pytest.approx(8.0, abs=0.05)
    assert width_at(5.0) == pytest.approx(7.0, abs=0.1)
    assert width_at(10.0) == pytest.approx(6.0, abs=0.1)
    assert width_at(21.0) == pytest.approx(4.0, abs=0.1)


def test_closed_roundabout_is_buffered_to_its_road_width():
    bbox = london_bbox()
    centre_lon, centre_lat = -0.1275, 51.5008
    ring = [
        [centre_lon - 0.00002, centre_lat - 0.00002],
        [centre_lon + 0.00002, centre_lat - 0.00002],
        [centre_lon + 0.00002, centre_lat + 0.00002],
        [centre_lon - 0.00002, centre_lat + 0.00002],
        [centre_lon - 0.00002, centre_lat - 0.00002],
    ]
    road = _surface_zones(bbox, make_scene({
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"tags": {
            "highway": "residential", "junction": "roundabout", "width": "8"
        }},
    }))["road"]

    assert road is not None
    assert road.area > 2e-9
    assert road.bounds[2] - road.bounds[0] >= 7.5 / 111_320.0


def test_export_mesh_includes_recessed_roads_and_water():
    bbox = london_bbox()
    dem = london_dem()
    features = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50082], [-0.12741, 51.50082],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50082],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}

    mesh, stats = build_full_mesh(bbox, dem, Scene.from_geojson(features), include_buildings=False)

    assert stats["road_meshes"] == 1
    assert stats["water_meshes"] == 1
    assert not mesh.is_empty
    assert mesh.is_watertight

    flat_dem = [{**point, "elev": 10.0} for point in dem]
    flat_mesh, _ = build_full_mesh(
        bbox, flat_dem, Scene.from_geojson(features), include_buildings=False
    )
    z_values = set(round(float(z), 3) for z in flat_mesh.vertices[:, 2])
    assert -0.5 in z_values
    assert -1.0 in z_values


@pytest.mark.parametrize(
    ("depth_mode", "depth_m"),
    [("bottom", 10.0), ("fixed", 2.0)],
)
def test_diagonal_surface_intersections_do_not_leave_triangular_holes(
    depth_mode, depth_m
):
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.50071], [-0.12741, 51.50089],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50076], [-0.12741, 51.50076],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50076],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
        surface_depth_mode=depth_mode,
        surface_depth_m=depth_m,
    )

    assert stats["road_meshes"] >= 1
    assert stats["water_meshes"] == 1
    assert mesh.is_watertight
    top_triangles = []
    for face in mesh.faces:
        first, second, third = mesh.vertices[face]
        normal_z = (
            (second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0])
        )
        if abs(normal_z) > 1e-8:
            top_triangles.append(Polygon([
                (first[0], first[1]),
                (second[0], second[1]),
                (third[0], third[1]),
            ]))
    bbox = london_bbox()
    patch = box(
        -bbox.width_m / 2, -bbox.height_m / 2,
        bbox.width_m / 2, bbox.height_m / 2,
    )
    # Boolean triangulation can leave a sub-micron projected rounding sliver
    # at the patch crop boundary; it is far below printable resolution.
    assert patch.difference(unary_union(top_triangles)).area < 2e-5
