"""Terrain solids, overlap ownership, recess depths, assembly gaps and cropping."""
import dataclasses
import pytest
import trimesh
from shapely.geometry import box, Point, Polygon

from app.render_profiles import RenderProfile
from app.services.dem import _add_patch_corners
from app.services.mesh import build_full_mesh
from app.services.parts import PART_COLORS
from app.services.solids import _close_terrain_surface, _signed_volume, _surface_boundary_edges, unpinch
from app.services.surfaces import _surface_cut_volume, _surface_footprint
from app.services.terrain import _assign_intersections_by_class, build_terrain_mesh, _build_terrain_parts
from app.services.scene import Scene
from tests.helpers import (
    assert_separate_watertight_parts,
    flat_patch,
    Frame,
    interface_vertex_ratio,
    london_bbox,
    london_building,
    london_dem,
    make_scene,
)
from app.render_profiles import MeshSettings


def test_terrain_mesh_is_watertight():
    """Terrain is exported as a closed, printable solid."""
    m = build_terrain_mesh(london_bbox(), london_dem(), scale=1.0)
    assert not m.is_empty, "terrain mesh should not be empty"
    assert len(m.faces) > 0
    assert m.is_watertight
    assert m.is_winding_consistent

    # The common base stays below the one-metre water recess, even when this
    # particular export contains no water.
    assert m.bounds[0][2] <= -1.05


def test_terrain_mesh_preserves_adjacent_fixed_depth_feature_solids():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}

    mesh = build_terrain_mesh(
        london_bbox(), london_dem(), osm_features=Scene.from_geojson(features),
        surface_depth_mode="fixed", surface_depth_m=2.0,
    )

    assert mesh.is_watertight
    assert_separate_watertight_parts(mesh, {"terrain", "road"})
    assert interface_vertex_ratio(mesh, "road") >= 0.8
    assert tuple(PART_COLORS["road"]) in {
        tuple(color) for color in mesh.visual.face_colors
    }


@pytest.mark.parametrize(
    ("priority_class", "lower_class"),
    [
        ("building", "terrain"),
        ("wall", "road"),
        ("structure", "water"),
        ("bridge", "railway"),
    ],
)
def test_protected_solid_class_owns_intersecting_volume(
    priority_class, lower_class
):
    lower = trimesh.creation.box(extents=[4, 4, 4])
    lower.visual.face_colors = PART_COLORS[lower_class]
    protected = trimesh.creation.box(extents=[2, 2, 4])
    protected.apply_translation([0, 0, 1])
    protected.visual.face_colors = PART_COLORS[priority_class]

    report = {}
    lower_result, protected_result = _assign_intersections_by_class(
        [lower, protected], report
    )

    assert lower_result.is_watertight
    assert protected_result.is_watertight
    assert lower_result.volume == pytest.approx(52.0)
    assert protected_result.volume == pytest.approx(16.0)
    assert report == {
        "candidate_pairs": 1,
        "resolved_targets": 1,
        "unresolved_targets": 0,
    }
    assert tuple(lower_result.visual.face_colors[0]) == tuple(
        PART_COLORS[lower_class]
    )
    assert tuple(protected_result.visual.face_colors[0]) == tuple(
        PART_COLORS[priority_class]
    )


def test_intersection_assignment_normalizes_inward_wound_solids():
    terrain = trimesh.creation.box(extents=[4, 4, 4])
    terrain.visual.face_colors = PART_COLORS["terrain"]
    building = trimesh.creation.box(extents=[2, 2, 4])
    building.invert()
    building.visual.face_colors = PART_COLORS["building"]
    assert not building.is_volume

    terrain_result, building_result = _assign_intersections_by_class(
        [terrain, building]
    )

    assert terrain_result.is_volume
    assert building_result.is_volume
    assert terrain_result.volume == pytest.approx(48.0)
    assert building_result.volume == pytest.approx(16.0)


def test_intersection_assignment_ignores_non_volume_cutters():
    terrain = trimesh.creation.box(extents=[4, 4, 4])
    terrain.visual.face_colors = PART_COLORS["terrain"]
    building = trimesh.creation.box(extents=[2, 2, 4])
    building.update_faces([0, 1])
    building.remove_unreferenced_vertices()
    building.visual.face_colors = PART_COLORS["building"]
    assert not building.is_volume

    results = _assign_intersections_by_class([terrain, building])

    assert len(results) == 2
    assert any(part.is_volume and part.volume == pytest.approx(64.0)
               for part in results)


def test_intersection_assignment_preserves_overlapping_peer_bridges():
    first = trimesh.creation.box(extents=[4, 2, 1])
    second = trimesh.creation.box(extents=[2, 4, 1])
    first.visual.face_colors = PART_COLORS["bridge"]
    second.visual.face_colors = PART_COLORS["bridge"]

    results = _assign_intersections_by_class([first, second])

    assert len(results) == 2
    assert [part.volume for part in results] == pytest.approx([8.0, 8.0])


def test_full_mesh_combines_terrain_and_buildings():
    bbox = london_bbox()
    dem = london_dem()
    osm = {"type": "FeatureCollection",
           "features": [london_building(), {"type": "Feature",
                                              "geometry": {"type": "LineString",
                                                           "coordinates": [[0, 0], [1, 1]]},
                                              "properties": {"tags": {"nope": "yes"}}}]}
    m, stats = build_full_mesh(bbox, dem, Scene.from_geojson(osm), scale=1.0,
                               include_terrain=True, include_buildings=True)
    assert not m.is_empty
    assert stats["terrain_triangles"] > 0
    assert stats["building_meshes"] == 1
    assert stats["buildings_with_height_tag"] == 1
    assert m.is_winding_consistent


def test_single_solid_models_a_recess_without_adding_the_insert_back():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}
    defaults = MeshSettings(assembly_mode="single_watertight_solid", road_recess_m=0.5)

    parts = _build_terrain_parts(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        include_water=False,
        include_railways=False,
        render_defaults=defaults,
    )

    assert set(parts) == {"terrain"}
    assert parts["terrain"].is_watertight
    assert parts["terrain"].metadata["integrated_recess_counts"] == {
        "road": 1,
    }

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        include_buildings=False,
        include_water=False,
        include_railways=False,
        render_defaults=defaults,
    )

    assert mesh.is_watertight
    assert len(mesh.split()) == 1
    assert stats["road_meshes"] == 1
    assert stats["semantic_collision_validation"] == {
        "strategy": "direct_union",
    }


def test_single_solid_adds_a_raised_surface_without_cutting_terrain():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"railway": "rail"}},
    }]}
    defaults = MeshSettings(assembly_mode="single_watertight_solid", railway_offset_m=-0.5)

    parts = _build_terrain_parts(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        include_roads=False,
        include_water=False,
        render_defaults=defaults,
    )
    baseline = _build_terrain_parts(
        london_bbox(), london_dem(), make_scene(),
        include_roads=False,
        include_water=False,
        render_defaults=defaults,
    )

    assert set(parts) == {"terrain", "railway"}
    assert parts["terrain"].volume == pytest.approx(
        baseline["terrain"].volume
    )
    assert parts["railway"].bounds[1][2] > parts["terrain"].bounds[0][2]


def test_fixed_surface_depth_carves_one_terrain_body_from_offset_top():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}

    fixed = _build_terrain_parts(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        surface_depth_mode="fixed", surface_depth_m=0.25,
    )
    default = _build_terrain_parts(london_bbox(), london_dem(), Scene.from_geojson(features))
    road = fixed["road"]
    top_count = len(road.vertices) // 2
    top_z = road.vertices[:top_count, 2]
    bottom_z = road.vertices[top_count:, 2]
    default_road_top = default["road"].vertices[
        :len(default["road"].vertices) // 2, 2
    ]

    assert road.is_watertight
    assert top_z == pytest.approx(default_road_top)
    assert any(value == pytest.approx(2.5) for value in top_z)
    assert (top_z - bottom_z).min() == pytest.approx(0.25)
    assert (top_z - bottom_z).max() == pytest.approx(0.25)

    terrain_body = fixed["terrain"]
    assert terrain_body.is_watertight
    assert all(component.is_watertight for component in terrain_body.split())
    # The terrain starts as one solid and is Boolean-cut by the road's full
    # visible slot.  No separately assembled terrain underlay is needed.
    assert "terrain_underlay" not in fixed
    baseline = _build_terrain_parts(london_bbox(), london_dem(), make_scene())
    assert terrain_body.volume < baseline["terrain"].volume

    fused, _stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        include_buildings=False,
        surface_depth_mode="fixed",
        surface_depth_m=0.25,
    )
    assert fused.is_watertight
    assert_separate_watertight_parts(fused, {"terrain", "road"})
    assert interface_vertex_ratio(fused, "road") >= 0.8

    deep = _build_terrain_parts(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        surface_depth_mode="fixed", surface_depth_m=10.0,
    )
    deep_road = deep["road"]
    # Fixed depth grows the terrain base instead of silently becoming a
    # to-bottom cut, preserving material below the insert.
    assert deep["terrain"].bounds[0][2] < deep_road.bounds[0][2]


def test_flat_fixed_depth_gives_each_solid_a_flat_underside_above_the_base():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.50075], [-0.12741, 51.50085],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}

    parts = _build_terrain_parts(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        surface_depth_mode="flat_fixed", surface_depth_m=0.25,
    )
    road, terrain = parts["road"], parts["terrain"]
    top_count = len(road.vertices) // 2
    top_z = road.vertices[:top_count, 2]
    bottom_z = road.vertices[top_count:, 2]

    assert road.is_watertight and terrain.is_watertight
    assert top_z.max() - top_z.min() > 0.1
    assert bottom_z.max() == pytest.approx(bottom_z.min())
    assert bottom_z[0] == pytest.approx(top_z.min() - 0.25)
    assert (top_z - bottom_z).min() == pytest.approx(0.25)
    [report] = road.metadata["flat_undersides"]
    assert report["underside_z_m"] == pytest.approx(bottom_z[0])
    # The terrain keeps a continuous floor below the hole in one body.
    assert terrain.bounds[0][2] <= bottom_z[0] - 1.0 + 1e-9
    assert len(terrain.split()) == 1

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
        surface_depth_mode="flat_fixed", surface_depth_m=0.25,
    )
    assert mesh.is_watertight
    assert stats["flat_fixed_applied"] is True
    assert stats["flat_solid_undersides"][0]["category"] == "road"


def test_flat_fixed_depth_is_ignored_for_a_single_watertight_solid():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
        surface_depth_mode="flat_fixed", surface_depth_m=0.25,
        render_defaults=MeshSettings(assembly_mode="single_watertight_solid"),
    )

    assert stats["flat_fixed_applied"] is False
    assert stats["flat_solid_undersides"] == []


def _terrain_hole(terrain, z):
    """Return the plan area removed from the patch at height ``z``."""
    section = terrain.section(
        plane_origin=[0, 0, z], plane_normal=[0, 0, 1]
    )
    (min_x, min_y, _), (max_x, max_y, _) = terrain.bounds
    # Even-odd: a loop inside another one is a hole in it.
    material = Polygon()
    for loop in section.discrete:
        material = material.symmetric_difference(Polygon(loop[:, :2]).buffer(0))
    return box(min_x, min_y, max_x, max_y).difference(material)


def test_directional_assembly_gaps_widen_and_lower_terrain_holes():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.50075], [-0.12741, 51.50085],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}
    flat_dem = [{**point, "elev": 10.0} for point in london_dem()]
    options = dict(surface_depth_mode="flat_fixed", surface_depth_m=1.0)
    tight = _build_terrain_parts(london_bbox(), flat_dem, Scene.from_geojson(features), **options)
    loose = _build_terrain_parts(
        london_bbox(), flat_dem, Scene.from_geojson(features),
        assembly_horizontal_gap_m=0.3,
        assembly_vertical_gap_m=0.1,
        **options,
    )
    road = loose["road"]
    underside = road.bounds[0][2]

    assert road.vertices == pytest.approx(tight["road"].vertices)
    assert loose["terrain"].is_watertight
    assert len(loose["terrain"].split()) == 1
    report = loose["terrain"].metadata["assembly_gap"]
    assert report["applied_horizontal_m"] == 0.3
    assert report["applied_vertical_m"] == 0.1
    footprint = _surface_footprint(road)

    (min_x, min_y, _), (max_x, max_y, _) = loose["terrain"].bounds
    expected = footprint.buffer(0.3).intersection(
        box(min_x, min_y, max_x, max_y)
    )
    hole = _terrain_hole(loose["terrain"], underside + 0.1)
    assert hole.symmetric_difference(expected).area < 0.03 * expected.area
    assert hole.buffer(1e-6).covers(footprint)
    # Only the vertical gap lowers the hole floor; the horizontal value does
    # not add depth. The terrain keeps its structural layer below that floor.
    assert not _terrain_hole(loose["terrain"], underside - 0.05).is_empty
    assert _terrain_hole(loose["terrain"], underside - 0.15).is_empty
    assert loose["terrain"].bounds[0][2] == pytest.approx(underside - 0.1 - 1.0)


def test_assembly_gap_converts_output_mm_and_is_skipped_for_single_solid():
    features = {"features": [{
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1275, 51.50071], [-0.1275, 51.50089],
        ]},
        "properties": {"tags": {"highway": "residential"}},
    }]}
    defaults = MeshSettings(assembly_horizontal_gap_mm=0.15, assembly_vertical_gap_mm=0.05, minimum_wall_mm=0.8)

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), scale=0.1, include_buildings=False,
        render_defaults=defaults,
    )
    assert mesh.is_watertight
    report = stats["assembly_gap"]
    assert report["requested_horizontal_m"] == pytest.approx(1.5)
    assert report["requested_vertical_m"] == pytest.approx(0.5)
    assert report["applied_horizontal_mm"] == pytest.approx(0.15)
    assert report["applied_vertical_mm"] == pytest.approx(0.05)

    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), scale=0.1, include_buildings=False,
        render_defaults=dataclasses.replace(defaults, assembly_mode="single_watertight_solid"),
    )
    assert stats["assembly_gap"]["applied_horizontal_mm"] == 0.0
    assert stats["assembly_gap"]["applied_vertical_mm"] == 0.0


def test_assembly_gap_cuts_a_wider_deeper_socket_for_buildings():
    defaults = MeshSettings(assembly_horizontal_gap_mm=0.15, assembly_vertical_gap_mm=0.05, minimum_wall_mm=0.8)
    common = dict(
        include_roads=False,
        include_water=False,
        include_railways=False,
        include_walls=False,
        include_structures=False,
    )
    tight, _tight_stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(london_building()),
        render_defaults=dataclasses.replace(
            defaults, assembly_horizontal_gap_mm=0.0, assembly_vertical_gap_mm=0.0),
        **common,
    )
    loose, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(london_building()),
        render_defaults=defaults,
        **common,
    )

    def terrain(mesh):
        return next(
            component
            for component in mesh.split(only_watertight=False)
            if tuple(component.visual.face_colors[0])
            == tuple(PART_COLORS["terrain"])
        )

    report = stats["assembly_gap"]
    assert loose.is_watertight
    assert report["building_holes_with_gap"] == 1
    assert report["building_holes_without_gap"] == 0
    assert report["applied_horizontal_mm"] == pytest.approx(0.15)
    assert report["applied_vertical_mm"] == pytest.approx(0.05)
    tight_terrain = terrain(tight)
    loose_terrain = terrain(loose)
    building = next(
        component for component in tight.split(only_watertight=False)
        if tuple(component.visual.face_colors[0])
        == tuple(PART_COLORS["building"])
    )
    underside = building.bounds[0][2]
    assert _terrain_hole(loose_terrain, underside + 0.05).area > _terrain_hole(
        tight_terrain, underside + 0.05
    ).area
    # The ordinary socket stops at the building's underside; the loose
    # socket continues below it by the requested clearance.
    assert not _terrain_hole(tight_terrain, underside - 0.01).covers(Point(0.0, 0.0))
    assert _terrain_hole(loose_terrain, underside - 0.01).covers(Point(0.0, 0.0))


def test_assembly_gap_applies_to_every_hole_of_a_crossing_network():
    def line(coordinates, tags):
        return {"geometry": {"type": "LineString", "coordinates": coordinates},
                "properties": {"tags": tags}}

    features = {"features": [
        line([[-0.12759, 51.50075], [-0.12741, 51.50085]],
             {"highway": "residential"}),
        line([[-0.12759, 51.50088], [-0.12741, 51.50072]],
             {"highway": "footway"}),
        line([[-0.1275, 51.50071], [-0.1275, 51.50089]],
             {"waterway": "stream", "width": "2 m"}),
        line([[-0.12755, 51.50071], [-0.12755, 51.50089]],
             {"railway": "rail"}),
    ]}

    for mode in ("bottom", "fixed", "flat_fixed"):
        _mesh, stats = build_full_mesh(
            london_bbox(), london_dem(), Scene.from_geojson(features), include_buildings=False,
            surface_depth_mode=mode,
            render_defaults=MeshSettings(assembly_horizontal_gap_mm=0.15, assembly_vertical_gap_mm=0.05, minimum_wall_mm=0.8),
        )
        assert stats["assembly_gap"]["holes_without_gap"] == 0
        assert stats["assembly_gap"]["holes_with_gap"] >= 4


def test_assembly_gap_shrinks_instead_of_swallowing_a_terrain_strip():
    features = {"features": [
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, lat], [-0.12741, lat],
        ]}, "properties": {"tags": {"highway": "residential", "width": "1"}}}
        for lat in (51.50077, 51.50077 + 0.0000225)
    ]}
    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features), scale=1.0, include_buildings=False,
        render_defaults=MeshSettings(assembly_horizontal_gap_mm=2.0, assembly_vertical_gap_mm=0.05, minimum_wall_mm=0.8),
    )

    report = stats["assembly_gap"]
    assert report["reduced_to_preserve_terrain"] is True
    assert 0 < report["applied_horizontal_mm"] < 2.0
    assert report["applied_vertical_mm"] == pytest.approx(0.05)


def test_crop_boundary_extrapolates_dem_plane_without_corner_spikes():
    bbox = london_bbox()
    origin_lon = (bbox.west + bbox.east) / 2
    origin_lat = (bbox.south + bbox.north) / 2
    dem = []
    for lon in (-0.12755, -0.12745):
        for lat in (51.50075, 51.50085):
            # An exact plane in local degree offsets.
            elev = 100 + 20_000 * (lon - origin_lon) + 30_000 * (lat - origin_lat)
            dem.append({"lon": lon, "lat": lat, "elev": elev})

    extended = _add_patch_corners(bbox, dem)
    for point in extended:
        expected = (
            100
            + 20_000 * (point["lon"] - origin_lon)
            + 30_000 * (point["lat"] - origin_lat)
        )
        assert point["elev"] == pytest.approx(expected, abs=1e-6)


def test_single_solid_profile_unions_a_simple_terrain_patch():
    bbox, dem = flat_patch()
    profile = RenderProfile(output={"assembly_mode": "single_watertight_solid"})
    mesh, stats = build_full_mesh(
        bbox, dem, make_scene(), include_buildings=False,
        render_defaults=profile.mesh_settings(),
    )

    assert mesh.is_watertight
    assert len(mesh.split()) == 1
    assert stats["assembly_mode"] == "single_watertight_solid"
    assert stats["mesh_validation"]["connected_components"] == 1
    assert stats["mesh_validation"]["degenerate_faces"] == 0
    assert stats["mesh_validation"]["is_volume"] is True

def test_single_solid_preserves_detached_watertight_components():
    bbox, dem = flat_patch()
    feature = {"type": "Feature", "properties": {"tags": {"building:part": "yes", "height": "15", "min_height": "10"}}, "geometry": {"type": "Polygon", "coordinates": [[
        [10.002, 45.002], [10.003, 45.002], [10.003, 45.003],
        [10.002, 45.003], [10.002, 45.002],
    ]]}}
    profile = RenderProfile(
        output={"assembly_mode": "single_watertight_solid"},
        buildings={"light_structures": "as_mapped"},
    )

    mesh, stats = build_full_mesh(
        bbox, dem, make_scene(feature), render_defaults=profile.mesh_settings()
    )

    validation = stats["mesh_validation"]
    assert mesh.is_watertight
    assert validation["connected_components"] == 2
    assert validation["disconnected_components"] == 1
    assert all(component["watertight"] for component in validation["component_validation"])
    assert all(component["is_volume"] for component in validation["component_validation"])


def _climbing_road(rise_m, **options):
    """A 200 m road climbing 20 m (a 10 % slope), DEM every 10 m."""
    frame = Frame(10.0, 45.0)
    bbox = frame.bbox(0, 0, 200, 40)
    dem = frame.dem(lambda x, _y: 0.1 * x, 0, 0, 200, 40, 10)
    road = frame.line([(5, 20), (195, 20)], highway="residential")
    return _build_terrain_parts(
        bbox, dem, make_scene(road), surface_depth_mode="flat_fixed",
        surface_depth_m=0.5, render_defaults=MeshSettings(flat_segment_rise_m=rise_m), **options)


@pytest.mark.parametrize("gap", [0.0, 0.3])
def test_flat_fixed_cuts_a_climbing_road_into_pieces_with_their_own_undersides(gap):
    parts = _climbing_road(4.0, assembly_horizontal_gap_m=gap, assembly_vertical_gap_m=gap / 3)
    pieces = parts["road"].split(only_watertight=False)
    reports = parts["road"].metadata["flat_undersides"]

    assert len(pieces) == len(reports) >= 4
    for piece in pieces:
        assert piece.is_volume
    for report in reports:
        # The ground under a piece spans the limit plus at most one DEM
        # triangle (1 m here); the piece is 0.5 m thick at its lowest point.
        assert report["top_max_m"] - report["top_min_m"] <= 4.0 + 1.0 + 1e-6
        assert report["underside_z_m"] == pytest.approx(report["top_min_m"] - 0.5)
    terrain = parts["terrain"]
    assert terrain.is_volume and len(terrain.split()) == 1
    # Each hole piece reaches below its insert piece: nothing overlaps.
    assert abs(_signed_volume(terrain.intersection(parts["road"]))) < 1e-3
    assert terrain.metadata["assembly_gap"]["holes_without_gap"] == 0


def test_flat_fixed_keeps_one_piece_without_a_segment_rise():
    parts = _climbing_road(0.0)

    [report] = parts["road"].metadata["flat_undersides"]
    assert report["top_max_m"] - report["top_min_m"] > 18.0


def test_unpinch_separates_pieces_that_share_a_whole_wall_top():
    road = _climbing_road(4.0)["road"].copy()
    pieces = len(road.split(only_watertight=False))
    road.merge_vertices()  # what a Boolean step's input may look like
    assert not road.is_volume

    fixed, split = unpinch(road)

    assert split > 0
    assert fixed.is_volume
    assert len(fixed.split(only_watertight=False)) == pieces
    assert fixed.volume == pytest.approx(road.volume)


def _pinched_insert(base_z):
    """A top-first insert whose outline (a ring of cells) touches itself at
    one corner, like a street grid or a sidewalk ring."""
    cells = {(0, 0), (1, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)}
    index, top, faces = {}, [], []

    def vertex(i, j):
        if (i, j) not in index:
            index[(i, j)] = len(top)
            top.append((i * 5.0, j * 5.0, 10.0))
        return index[(i, j)]

    for i, j in sorted(cells):
        a, b, c, d = vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)
        faces.extend([[a, b, c], [a, c, d]])
    return _close_terrain_surface(top, faces, _surface_boundary_edges(faces), base_z)


def test_a_pinched_insert_still_cuts_its_slot_in_the_terrain():
    # An insert touching itself at a corner (a street grid, a sidewalk net)
    # must still yield a valid cutter, or the terrain covers the road.
    insert = _pinched_insert(8.0)
    assert not insert.is_volume

    cutter = _surface_cut_volume(insert, 20.0)

    assert cutter is not None and cutter.is_volume
    assert cutter.volume == pytest.approx(7 * 25.0 * (20.01 - 8.0))

