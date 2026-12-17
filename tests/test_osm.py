"""Unit tests for the OSM service (no network)."""
import pytest
from shapely.geometry import shape

from app.cache import TTLCache
from app.services.geo import BBoxMetrics
from app.services.osm import OSMSource, OSMSourceUnavailable
from app.services.scene import (
    Scene,
    SceneFeature,
    VerticalRelation,
    VerticalRelationGraph,
    build_vertical_relation_graph,
    semantic_properties,
)
from tests.helpers import make_scene


def _bbox(w=-0.1280, s=51.5040, e=-0.1268, n=51.5052):
    return BBoxMetrics.from_bbox(w, s, e, n)


def _fake_element(tags, geom_type="Polygon", geom_coords=None):
    return {
        "type": "way",
        "id": 1,
        "tags": tags,
        "geometry": {
            "type": geom_type,
            "coordinates": geom_coords or (
                [[[-0.1280, 51.5040], [-0.1268, 51.5040],
                  [-0.1268, 51.5052], [-0.1280, 51.5052], [-0.1280, 51.5040]]]
                if geom_type == "Polygon"
                else [[[-0.1280, 51.5040], [-0.1268, 51.5040]]] * 2
            ),
        },
    }


def _scene_line(osm_id, tags, coordinates):
    return {
        "type": "Feature",
        "properties": {"osm_type": "way", "osm_id": osm_id, "tags": tags},
        "geometry": {"type": "LineString", "coordinates": coordinates},
    }


def test_vertical_graph_records_bridge_order_without_metre_offset():
    bridge = _scene_line(10, {"highway": "primary", "bridge": "yes", "layer": "3"}, [(0, 0), (2, 0)])
    river = _scene_line(11, {"waterway": "stream"}, [(1, -1), (1, 1)])

    graph = build_vertical_relation_graph([bridge, river])

    assert [relation.to_dict() for relation in graph.relations] == [{
        "source_id": "way/10", "target_id": "way/11",
        "relation": "above", "reason": "bridge",
    }]
    assert graph.conflicts == ()


def test_vertical_graph_uses_layer_only_as_ordering_and_keeps_plain_crossing_unknown():
    upper = _scene_line(20, {"highway": "primary", "layer": "2"}, [(0, 0), (2, 0)])
    lower = _scene_line(21, {"railway": "rail", "layer": "-1"}, [(1, -1), (1, 1)])
    plain_a = _scene_line(22, {"highway": "residential"}, [(3, 0), (5, 0)])
    plain_b = _scene_line(23, {"highway": "residential"}, [(4, -1), (4, 1)])

    graph = build_vertical_relation_graph([upper, lower, plain_a, plain_b])

    assert [relation.to_dict() for relation in graph.relations] == [{
        "source_id": "way/20", "target_id": "way/21",
        "relation": "above", "reason": "layer_order",
    }]


def test_vertical_graph_reports_contradictory_vertical_tags():
    contradictory = _scene_line(
        30, {"highway": "service", "bridge": "yes", "tunnel": "yes"}, [(0, 0), (1, 0)]
    )

    graph = build_vertical_relation_graph([contradictory])

    assert [conflict.to_dict() for conflict in graph.conflicts] == [{
        "source_id": "way/30", "target_id": "way/30",
        "relation": "conflicts", "reason": "bridge_and_tunnel",
    }]


def test_vertical_graph_connects_surface_transport_at_shared_endpoint():
    first = _scene_line(40, {"highway": "residential"}, [(0, 0), (1, 0)])
    second = _scene_line(41, {"highway": "service"}, [(1, 0), (1, 1)])

    graph = build_vertical_relation_graph([first, second])

    assert [relation.to_dict() for relation in graph.relations] == [{
        "source_id": "way/40", "target_id": "way/41",
        "relation": "connects", "reason": "shared_endpoint",
    }]


def test_vertical_graph_resolves_ford_and_culvert_road_water_crossings():
    road_ford = _scene_line(
        42, {"highway": "track", "ford": "yes"}, [(0, 0), (2, 0)]
    )
    stream = _scene_line(43, {"waterway": "stream"}, [(1, -1), (1, 1)])
    road = _scene_line(44, {"highway": "primary"}, [(3, 0), (5, 0)])
    culvert = _scene_line(
        45, {"waterway": "stream", "tunnel": "culvert"},
        [(4, -1), (4, 1)],
    )

    graph = build_vertical_relation_graph([road_ford, stream, road, culvert])

    assert [relation.to_dict() for relation in graph.relations] == [
        {"source_id": "way/42", "target_id": "way/43",
         "relation": "connects", "reason": "ford"},
        {"source_id": "way/45", "target_id": "way/44",
         "relation": "below", "reason": "culvert"},
    ]


def test_vertical_graph_accepts_bridge_over_tunnel_but_validates_order_cycles():
    bridge = _scene_line(50, {"highway": "primary", "bridge": "yes"}, [(0, 0), (2, 0)])
    tunnel = _scene_line(51, {"railway": "rail", "tunnel": "yes"}, [(1, -1), (1, 1)])

    graph = build_vertical_relation_graph([bridge, tunnel])
    assert [relation.to_dict() for relation in graph.relations] == [{
        "source_id": "way/50", "target_id": "way/51",
        "relation": "above", "reason": "bridge",
    }]
    assert graph.conflicts == ()

    cyclic = VerticalRelationGraph(
        node_ids=("a", "b"),
        relations=(
            VerticalRelation("a", "b", "above", "fixture"),
            VerticalRelation("b", "a", "above", "fixture"),
        ),
        conflicts=(),
    ).validate()
    assert [conflict.reason for conflict in cyclic.conflicts] == ["vertical_order_cycle"]


def test_normalise_preserves_all_building_ring_points():
    ring = [
        [-0.1280, 51.5040], [-0.1268, 51.5040],
        [-0.1268, 51.5052], [-0.1280, 51.5052], [-0.1280, 51.5040],
    ]
    out = OSMSource._normalise_elements([{
        "type": "way", "id": 7, "tags": {"building": "yes"},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }])

    assert out[0]["geometry"] == {"type": "Polygon", "coordinates": [ring]}


def test_normalise_preserves_raw_overpass_building_nodes():
    nodes = [
        {"lon": -0.1280, "lat": 51.5040},
        {"lon": -0.1268, "lat": 51.5040},
        {"lon": -0.1268, "lat": 51.5052},
        {"lon": -0.1280, "lat": 51.5052},
        {"lon": -0.1280, "lat": 51.5040},
    ]
    out = OSMSource._normalise_elements([{
        "type": "way", "id": 8, "tags": {"building": "yes"},
        "geometry": nodes,
    }])

    assert len(out[0]["geometry"]["coordinates"][0]) == 5


def test_normalise_preserves_directed_coastline_as_line():
    nodes = [
        {"lon": -0.1275, "lat": 51.5000},
        {"lon": -0.1275, "lat": 51.5010},
    ]
    out = OSMSource._normalise_elements([{
        "type": "way", "id": 9,
        "tags": {"natural": "coastline"}, "geometry": nodes,
    }])

    assert out[0]["geometry"] == {
        "type": "LineString",
        "coordinates": [[-0.1275, 51.5000], [-0.1275, 51.5010]],
    }
    assert out[0]["properties"].get("scene_type") == "Coastline"
    assert out[0]["properties"].get("vertical_policy") == "shore_constraint"


@pytest.mark.parametrize(("tags", "expected"), [
    ({"building:part": "yes"}, ("building", "BuildingPart", "area", "elevated_part")),
    ({"man_made": "bridge"}, ("structure", "BridgeStructure", "area", "bridge_deck")),
    ({"highway": "primary", "bridge": "yes"}, ("road", "TransportSurface", "line_or_area", "transport")),
    ({"highway": "footway", "footway": "sidewalk"}, ("road", "ActiveTravelSurface", "line_or_area", "surface")),
    ({"waterway": "stream"}, ("water", "Watercourse", "line_or_area", "flowing_water")),
    ({"public_transport": "platform"}, ("railway", "RailPlatform", "area_or_line", "surface")),
    ({"aeroway": "taxiway"}, ("road", "TransportSurface", "line_or_area", "transport")),
    ({"amenity": "school"}, ("other", "Unclassified", "metadata_only", "none")),
])
def test_semantic_registry_has_stable_scene_and_policy_metadata(tags, expected):
    properties = semantic_properties(tags)
    assert tuple(properties[key] for key in (
        "semantic_family", "scene_type", "geometry_policy", "vertical_policy",
    )) == expected


def test_scene_feature_round_trip_preserves_provenance_and_adds_stable_id():
    feature = {
        "type": "Feature",
        "properties": {
            "osm_type": "relation", "osm_id": 42,
            "tags": {"building": "apartments"},
            "relation_members": [{"type": "way", "ref": 7, "role": "outer"}],
        },
        "geometry": {"type": "Polygon", "coordinates": []},
    }

    serialized = SceneFeature.from_geojson(feature).to_geojson()

    assert serialized["properties"]["scene_id"] == "relation/42"
    assert serialized["properties"]["scene_type"] == "Building"
    assert serialized["properties"]["relation_members"] == feature["properties"]["relation_members"]


def test_scene_feature_reports_stable_decisions_and_measurement_provenance():
    feature = SceneFeature.from_geojson({
        "type": "Feature",
        "properties": {"osm_type": "way", "osm_id": 9, "tags": {"building": "yes"}},
        "geometry": {"type": "Polygon", "coordinates": []},
    }).with_decision("rendered", "profile_enabled").with_measurement(
        "height", 6.0, "m", "profile_default", "inferred",
    )

    report = feature.decision_report()
    serialized = feature.to_geojson()["properties"]

    assert report["scene_id"] == "way/9"
    assert report["status"] == "rendered"
    assert report["measurements"][0]["source"] == "profile_default"
    assert serialized["rendering_decisions"] == report["decisions"]
    assert serialized["resolved_measurements"] == report["measurements"]


def test_scene_preserves_extra_properties_and_gives_fixture_features_stable_ids():
    collection = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "tags": {"highway": "service"},
                "height_estimated": 7.25,
                "caller_metadata": {"keep": True},
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [[0, 0], [1, 1]],
            },
        }],
        "diagnostics": {"source": "fixture"},
    }

    scene = Scene.from_geojson(collection)
    serialized = scene.to_geojson()

    assert scene.features[0].scene_id == "feature/0"
    assert serialized["features"][0]["properties"]["height_estimated"] == 7.25
    assert serialized["features"][0]["properties"]["caller_metadata"] == {"keep": True}
    assert serialized["diagnostics"] == collection["diagnostics"]


def test_scene_selection_recomputes_relationships_and_clipping_preserves_type():
    bridge = _fake_element(
        {"highway": "primary", "bridge": "yes"},
        "LineString",
        [[0, 0], [1, 1]],
    )
    bridge["properties"] = {
        "osm_type": "way", "osm_id": 1, "tags": bridge.pop("tags")
    }
    road = _fake_element(
        {"highway": "secondary"},
        "LineString",
        [[0, 1], [1, 0]],
    )
    road["properties"] = {
        "osm_type": "way", "osm_id": 2, "tags": road.pop("tags")
    }
    scene = make_scene(bridge, road)

    selected = scene.select(lambda feature: feature.osm_id == 1)
    clipped = selected.features[0].with_geometry({
        "type": "LineString", "coordinates": [[0, 0], [0.5, 0.5]],
    })

    assert selected.vertical_relations.node_ids == ("way/1",)
    assert selected.vertical_relations.relations == ()
    assert clipped.rule == selected.features[0].rule
    assert clipped.scene_id == "way/1"


def test_query_does_not_simplify_building_footprints_at_medium_lod(tmp_path):
    ring = [
        [-0.1280, 51.5040], [-0.1268, 51.5040],
        [-0.1268, 51.5052], [-0.1280, 51.5052], [-0.1280, 51.5040],
    ]
    osm = OSMSource(TTLCache(tmp_path / "kv.sqlite"))
    osm._query_source = lambda bbox, want: [{
        "type": "Feature",
        "properties": {"tags": {"building": "yes"}},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }]

    medium_bbox = BBoxMetrics.from_bbox(
        -0.1280, 51.5040, -0.1240, 51.5080, "med"
    )
    result = osm.query(medium_bbox, want=("buildings",))

    assert len(result["features"][0]["geometry"]["coordinates"][0]) == 5


def test_query_does_not_simplify_parking_area_boundaries_at_low_lod(tmp_path):
    ring = [
        [-0.1280, 51.5040], [-0.1278, 51.5040], [-0.1277, 51.5041],
        [-0.1277, 51.5043], [-0.1278, 51.5044], [-0.1280, 51.5044],
        [-0.1280, 51.5040],
    ]
    osm = OSMSource(TTLCache(tmp_path / "kv.sqlite"))
    osm._query_source = lambda bbox, want: [{
        "type": "Feature",
        "properties": {"tags": {"highway": "service", "area": "yes"}},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }]

    low_bbox = BBoxMetrics.from_bbox(-0.1280, 51.5040, -0.1080, 51.5240, "low")
    result = osm.query(low_bbox, want=("roads",))

    assert len(result["features"][0]["geometry"]["coordinates"][0]) == len(ring)


def test_normalise_drops_zero_area_nodes_and_ways():
    elems = [
        {"type": "node", "id": 9, "tags": {"building": "yes"}},
        {"type": "way", "id": 8, "tags": {"building": "yes"}, "geometry": {}},
        {"type": "way", "id": 7, "tags": {"building": "yes"},
         "geometry": {"type": "Polygon",
                      "coordinates": [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]]}},
    ]
    out = OSMSource._normalise_elements(elems)
    ids = [f["properties"]["osm_id"] for f in out]
    assert 9 not in ids and 8 not in ids
    assert 7 in ids


def test_normalise_reports_drop_reasons():
    diagnostics = {}
    out = OSMSource._normalise_elements(
        [
            {"type": "node", "id": 1, "tags": {"amenity": "shelter"}},
            {"type": "way", "id": 2, "tags": {"building": "yes"}},
            {
                "type": "way",
                "id": 3,
                "tags": {"building": "yes"},
                "geometry": [
                    {"lat": 51.5, "lon": -0.1},
                    {"lat": 51.5, "lon": -0.09},
                ],
            },
        ],
        diagnostics=diagnostics,
    )

    assert out == []
    assert diagnostics == {
        "queried_elements": 3,
        "normalized_features": 0,
        "dropped_elements": 3,
        "dropped_by_reason": {
            "zero_area_node": 1,
            "missing_geometry": 1,
            "unsupported_geometry": 1,
        },
    }


def test_normalise_converts_overpass_way_geometry():
    elems = [
        {
            "type": "way", "id": 10, "tags": {"building": "yes"},
            "geometry": [
                {"lat": 51.5, "lon": -0.1},
                {"lat": 51.5, "lon": -0.09},
                {"lat": 51.51, "lon": -0.09},
                {"lat": 51.51, "lon": -0.1},
                {"lat": 51.5, "lon": -0.1},
            ],
        },
        {
            "type": "way", "id": 11, "tags": {"highway": "primary"},
            "geometry": [
                {"lat": 51.5, "lon": -0.1},
                {"lat": 51.501, "lon": -0.09},
            ],
        },
    ]

    out = OSMSource._normalise_elements(elems)

    assert out[0]["geometry"] == {
        "type": "Polygon",
        "coordinates": [[
            [-0.1, 51.5], [-0.09, 51.5], [-0.09, 51.51],
            [-0.1, 51.51], [-0.1, 51.5],
        ]],
    }
    assert out[1]["geometry"] == {
        "type": "LineString",
        "coordinates": [[-0.1, 51.5], [-0.09, 51.501]],
    }


def test_normalise_assembles_multipolygon_with_hole_and_suppresses_members():
    outer_a = [
        {"lon": 0.0, "lat": 0.0},
        {"lon": 2.0, "lat": 0.0},
        {"lon": 2.0, "lat": 2.0},
    ]
    outer_b = [
        {"lon": 2.0, "lat": 2.0},
        {"lon": 0.0, "lat": 2.0},
        {"lon": 0.0, "lat": 0.0},
    ]
    inner = [
        {"lon": 0.5, "lat": 0.5},
        {"lon": 1.5, "lat": 0.5},
        {"lon": 1.5, "lat": 1.5},
        {"lon": 0.5, "lat": 1.5},
        {"lon": 0.5, "lat": 0.5},
    ]
    relation = {
        "type": "relation",
        "id": 100,
        "tags": {"type": "multipolygon", "natural": "water"},
        "members": [
            {"type": "way", "ref": 101, "role": "outer", "geometry": outer_a},
            {"type": "way", "ref": 102, "role": "outer", "geometry": outer_b},
            {"type": "way", "ref": 103, "role": "inner", "geometry": inner},
        ],
    }
    duplicated_member = {
        "type": "way",
        "id": 101,
        "tags": {"natural": "water"},
        "geometry": outer_a,
    }
    diagnostics = {}

    out = OSMSource._normalise_elements(
        [relation, duplicated_member], diagnostics=diagnostics
    )

    assert len(out) == 1
    feature = out[0]
    assert feature["properties"]["osm_type"] == "relation"
    assert feature["properties"]["semantic_family"] == "water"
    assert shape(feature["geometry"]).area == pytest.approx(3.0)
    assert diagnostics["dropped_by_reason"] == {"multipolygon_member_way": 1}


def test_coastline_member_ways_of_a_river_area_are_kept():
    # The Serchio mouth: the coastline across it is also the outer ring of
    # the river's water multipolygon.
    river_bank = [{"lon": 0.0, "lat": 1.0}, {"lon": 1.0, "lat": 1.0},
                  {"lon": 1.0, "lat": 0.0}]
    mouth = [{"lon": 1.0, "lat": 0.0}, {"lon": 0.0, "lat": 0.0},
             {"lon": 0.0, "lat": 1.0}]
    relation = {
        "type": "relation",
        "id": 200,
        "tags": {"type": "multipolygon", "natural": "water", "water": "river"},
        "members": [
            {"type": "way", "ref": 201, "role": "outer", "geometry": river_bank},
            {"type": "way", "ref": 202, "role": "outer", "geometry": mouth},
        ],
    }
    coastline = {"type": "way", "id": 202, "tags": {"natural": "coastline"},
                 "geometry": mouth}

    out = OSMSource._normalise_elements([relation, coastline])

    kinds = {f["properties"]["osm_type"]: f["geometry"]["type"] for f in out}
    assert kinds == {"relation": "Polygon", "way": "LineString"}


def test_member_ways_that_are_buildings_of_their_own_are_kept():
    # Torre del Mangia: the tower's outline is the outer ring of its crown,
    # the belfry core the hole of the ring above it.
    def square(x0, x1):
        return [{"lon": x, "lat": y} for x, y in
                ((x0, x0), (x1, x0), (x1, x1), (x0, x1), (x0, x0))]

    crown = {"type": "relation", "id": 300,
             "tags": {"type": "multipolygon", "building:part": "yes", "height": "85",
                      "min_height": "70"},
             "members": [{"type": "way", "ref": 301, "role": "outer", "geometry": square(0, 3)},
                         {"type": "way", "ref": 302, "role": "inner", "geometry": square(1, 2)}]}
    tower = {"type": "way", "id": 301, "tags": {"building": "yes", "height": "88"},
             "geometry": square(0, 3)}
    core = {"type": "way", "id": 302, "tags": {"building:part": "yes", "height": "102"},
            "geometry": square(1, 2)}
    copy = {"type": "way", "id": 302, "tags": {"building:part": "yes", "height": "85"},
            "geometry": square(1, 2)}
    diagnostics = {}
    out = OSMSource._normalise_elements([crown, tower, core], diagnostics=diagnostics)
    assert sorted(f["properties"]["osm_id"] for f in out) == [300, 301, 302]
    # A way repeating (a subset of) the relation's tags is the old style: dropped.
    out = OSMSource._normalise_elements([crown, tower, copy], diagnostics={})
    assert sorted(f["properties"]["osm_id"] for f in out) == [300, 301]


def test_normalise_preserves_railway_line_and_building_part_family():
    out = OSMSource._normalise_elements([
        {
            "type": "way",
            "id": 201,
            "tags": {"railway": "rail"},
            "geometry": [
                {"lon": 0.0, "lat": 0.0},
                {"lon": 1.0, "lat": 1.0},
            ],
        },
        {
            "type": "way",
            "id": 202,
            "tags": {"building:part": "yes", "height": "12"},
            "geometry": [
                {"lon": 0.0, "lat": 0.0},
                {"lon": 1.0, "lat": 0.0},
                {"lon": 1.0, "lat": 1.0},
                {"lon": 0.0, "lat": 1.0},
                {"lon": 0.0, "lat": 0.0},
            ],
        },
    ])

    assert out[0]["geometry"]["type"] == "LineString"
    assert out[0]["properties"]["semantic_family"] == "railway"
    assert out[1]["geometry"]["type"] == "Polygon"
    assert out[1]["properties"]["semantic_family"] == "building"


@pytest.mark.parametrize("aeroway", ["runway", "taxiway", "airstrip"])
def test_normalise_preserves_linear_aeroways(aeroway):
    elements = [{
        "type": "way",
        "id": 800,
        "tags": {"aeroway": aeroway},
        "geometry": [
            {"lon": 10.4000, "lat": 43.6940},
            {"lon": 10.4050, "lat": 43.6970},
        ],
    }]

    out = OSMSource._normalise_elements(elements)

    assert len(out) == 1
    assert out[0]["geometry"]["type"] == "LineString"
    assert out[0]["properties"]["semantic_family"] == "road"
    assert out[0]["properties"]["tags"]["aeroway"] == aeroway


def test_normalise_preserves_building_relation_membership_on_parts():
    ring = [
        {"lon": 0.0, "lat": 0.0},
        {"lon": 1.0, "lat": 0.0},
        {"lon": 1.0, "lat": 1.0},
        {"lon": 0.0, "lat": 1.0},
        {"lon": 0.0, "lat": 0.0},
    ]
    elements = [
        {
            "type": "relation",
            "id": 500,
            "tags": {"type": "building"},
            "members": [
                {"type": "way", "ref": 501, "role": "outline"},
                {"type": "way", "ref": 502, "role": "part"},
            ],
        },
        {
            "type": "way", "id": 501,
            "tags": {"building": "yes"}, "geometry": ring,
        },
        {
            "type": "way", "id": 502,
            "tags": {"building:part": "yes"}, "geometry": ring,
        },
    ]

    features = OSMSource._normalise_elements(elements)

    assert len(features) == 2
    assert all(
        feature["properties"]["building_relation_ids"] == [500]
        for feature in features
    )


def test_returns_empty_when_no_want(tmp_path):
    osm = OSMSource(TTLCache(tmp_path / "kv.sqlite"))
    result = osm.query(_bbox(), want=())
    assert result["features"] == []




# ── Source: the region stores ───────────────────────────────────────
class _FakeStore:
    def __init__(self, elements=(), counts=None, error=None):
        self.elements, self.counts, self.error = list(elements), counts or {}, error
        self.calls: list[dict] = []

    def query(self, rules):
        self.calls.append(rules)
        if self.error:
            raise self.error
        return list(self.elements)

    def count(self, rules):
        self.calls.append(rules)
        return {family: self.counts.get(family, 0) for family in rules}


class _FakeRegions:
    def __init__(self, *stores):
        self.stores = stores

    def stores_for(self, bbox):
        return [(f"region{i}", store) for i, store in enumerate(self.stores)]

    def coverage_of(self, bbox):
        return 1.0 if self.stores else 0.0

    def fingerprint(self):
        return "test@1"


def _source(tmp_path, *stores) -> OSMSource:
    return OSMSource(TTLCache(tmp_path / "kv.sqlite"), _FakeRegions(*stores))


def _rules(rules, family):
    return {(r.key, None if r.values is None else tuple(sorted(r.values)),
             None if r.exclude is None else tuple(sorted(r.exclude)),
             "".join(t[0] for t in sorted(r.types)))
            for r in rules.get(family, [])}


def test_query_reads_the_region_stores(tmp_path):
    store = _FakeStore([_fake_element(tags={"building": "house"})])
    osm = _source(tmp_path, store)

    result = osm.query(_bbox(), want=("buildings",))
    assert len(result["features"]) == 1
    f = result["features"][0]
    assert f["properties"]["tags"]["building"] == "house"
    assert f["geometry"]["type"] == "Polygon"
    assert result["diagnostics"]["coverage"] == 1.0
    assert result["diagnostics"]["normalization"] == {
        "queried_elements": 1,
        "normalized_features": 1,
        "dropped_elements": 0,
        "dropped_by_reason": {},
    }
    assert result["diagnostics"]["families"] == {"building": 1}
    assert result["diagnostics"]["vertical_relations"] == {
        "nodes": 1, "relations": [], "conflicts": [],
    }
    assert len(store.calls) == 1


def test_overlapping_regions_give_one_copy_in_overpass_order(tmp_path):
    house = _fake_element(tags={"building": "house"})
    pier = {"type": "node", "id": 91, "lon": -0.1274, "lat": 51.5045,
            "tags": {"bridge:support": "pier"}}
    osm = _source(tmp_path, _FakeStore([house]), _FakeStore([house, pier]))
    elements = osm._query_source(_bbox(), ("buildings", "structures"))
    assert [(f["properties"]["osm_type"], f["properties"]["osm_id"]) for f in elements] == [
        ("node", 91), ("way", 1)]


def test_no_region_here_is_reported(tmp_path):
    osm = _source(tmp_path)
    with pytest.raises(OSMSourceUnavailable, match="Regions page"):
        osm.query(_bbox(), want=("buildings",))
    with pytest.raises(OSMSourceUnavailable, match="Regions page"):
        OSMSource(TTLCache(tmp_path / "kv2.sqlite")).query(_bbox(), want=("buildings",))


def test_a_store_that_fails_is_reported(tmp_path):
    osm = _source(tmp_path, _FakeStore(error=OSError("disk I/O error")))
    with pytest.raises(OSMSourceUnavailable, match="disk I/O error"):
        osm._query_source(_bbox(), want=("buildings",))


def test_normalization_preserves_bridge_support_nodes(tmp_path):
    osm = _source(tmp_path, _FakeStore([{
        "type": "node", "id": 91,
        "lon": -0.1274, "lat": 51.5045,
        "tags": {"bridge:support": "pier"},
    }]))

    result = osm.query(_bbox(), want=("structures",))

    assert result["features"][0]["geometry"] == {
        "type": "Point", "coordinates": [-0.1274, 51.5045],
    }
    assert result["features"][0]["properties"]["scene_type"] == "BridgeSupport"


def test_semantic_results_are_cached_per_lod(tmp_path):
    """A second query of the same patch and detail does not read the store."""
    store = _FakeStore([_fake_element(tags={"building": "house"})])
    osm = _source(tmp_path, store)
    high = _bbox()
    medium = BBoxMetrics.from_bbox(
        high.west, high.south, high.east, high.north, "med"
    )

    high_result = osm.query(high, want=("buildings",))
    osm.query(high, want=("buildings",))
    medium_result = osm.query(medium, want=("buildings",))

    assert len(store.calls) == 2
    assert high_result["features"] == medium_result["features"]
    assert osm.cache.get(osm._semantic_cache_key(high, ("buildings",))) is not None
    assert osm.cache.get(osm._semantic_cache_key(medium, ("buildings",))) is not None


def test_cache_keys_follow_the_regions(tmp_path):
    osm = _source(tmp_path, _FakeStore())
    key = osm._semantic_cache_key(_bbox(), ("buildings",))
    osm.regions.fingerprint = lambda: "test@2"
    assert osm._semantic_cache_key(_bbox(), ("buildings",)) != key


def test_rules_for_buildings_roads_and_land_cover():
    rules = OSMSource._query_rules(_bbox(), ("buildings", "roads", "landuse"))
    expected_highways = (
        "bus_guideway", "busway", "cycleway", "escape", "footway", "living_street",
        "motorway", "motorway_link", "path", "pedestrian", "primary", "primary_link",
        "raceway", "residential", "road", "secondary", "secondary_link", "service",
        "steps", "tertiary", "tertiary_link", "track", "trunk", "trunk_link",
        "unclassified",
    )
    assert _rules(rules, "buildings") == {
        ("building", None, None, "nrw"), ("building:part", None, None, "nrw"),
        ("type", ("building",), None, "r")}
    assert _rules(rules, "roads") == {
        ("highway", expected_highways, None, "nrw"), ("amenity", ("parking",), None, "nrw"),
        ("aeroway", None, None, "nrw")}
    landuse = _rules(rules, "landuse")
    assert ("landuse", None, None, "nrw") in landuse
    assert ("natural", ("bare_rock", "beach", "grassland", "heath", "sand", "scree",
                        "scrub", "wood"), None, "rw") in landuse
    assert ("leisure", ("garden", "golf_course", "park", "pitch", "track"), None, "rw") in landuse
    assert ("amenity", ("grave_yard",), None, "rw") in landuse
    water = _rules(rules, "water")  # land cover takes water areas, not lines
    assert ("water", None, None, "nrw") in water
    assert ("natural", ("coastline",), None, "w") in water
    assert not any(key == "waterway" for key, *_ in water)
    box = (_bbox().west, _bbox().south, _bbox().east, _bbox().north)
    assert all(r.bbox == box for r in rules["buildings"])


def test_rules_for_railways_and_structures():
    rules = OSMSource._query_rules(_bbox(), ("railways", "structures"))
    railways = _rules(rules, "railways")
    assert ("disused:railway", None, None, "nrw") in railways
    assert ("public_transport", ("platform",), None, "nrw") in railways
    structures = {r.key: r for r in rules["structures"]}
    assert {"jetty", "bridge_pier", "embankment"} <= structures["man_made"].values
    assert structures["barrier"].values == {"wall", "retaining_wall", "city_wall", "fence", "hedge"}
    assert ("amenity", ("shelter",), None, "nrw") in _rules(rules, "structures")


def test_query_fetches_only_the_road_types_asked_for(tmp_path):
    store = _FakeStore()
    osm = _source(tmp_path, store)

    osm.query(_bbox(), want=("roads",), road_types=frozenset({"primary", "residential"}))

    highway = next(r for r in store.calls[0]["roads"] if r.key == "highway")
    assert highway.values == {"primary", "residential"}


def test_count_sums_the_stores_per_family(tmp_path):
    a = _FakeStore(counts={"buildings": 12, "railways": 1})
    b = _FakeStore(counts={"railways": 2})
    osm = _source(tmp_path, a, b)

    counts = osm.count(_bbox(), ("buildings", "railways"))

    assert counts == {"buildings": 12, "railways": 3}
    assert osm.count(_bbox(), ("buildings", "railways")) == counts  # cached
    assert len(a.calls) == 1


def test_coastline_search_margin_is_capped_on_large_patches():
    big = BBoxMetrics.from_bbox(8.7, 39.5, 9.9, 40.4)  # about 100 km
    coast = next(r for r in OSMSource._query_rules(big, ("water",))["water"]
                 if r.values == {"coastline"})
    assert 39.5 - coast.bbox[1] == pytest.approx(20_000 / 111_320.0, rel=1e-3)


def test_water_parts_fetch_only_their_rules():
    water = _rules(OSMSource._query_rules(_bbox(), ("lakes", "coast")), "water")
    assert ("natural", ("water",), None, "nrw") in water
    assert ("natural", ("coastline",), None, "w") in water
    assert not any(key == "waterway" for key, *_ in water)
    rivers = _rules(OSMSource._query_rules(_bbox(), ("rivers",)), "water")
    assert ("waterway", None, None, "nrw") in rivers
    assert not any(values == ("coastline",) for _k, values, *_ in rivers)


def test_major_rivers_leave_out_streams_ditches_and_drains():
    water = _rules(OSMSource._query_rules(_bbox(), ("major_rivers",)), "water")
    assert ("waterway", None, ("ditch", "drain", "stream"), "nrw") in water
    assert ("waterway", None, None, "nrw") not in water


def test_import_rules_cover_every_family_without_a_box():
    rules = OSMSource._query_rules(
        None, ("buildings", "roads", "water", "landuse", "railways", "structures"))
    assert set(rules) == {"buildings", "roads", "water", "landuse", "railways", "structures"}
    assert all(r.bbox is None for group in rules.values() for r in group)
    assert ("waterway", None, None, "nrw") in _rules(rules, "water")
