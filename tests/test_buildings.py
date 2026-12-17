"""Building complexes, ground under buildings, pads and volumes."""
import base64

import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

from app.services.buildings import (
    building_complexes,
    condition_dem_to_buildings,
    FOUNDATION_EMBED_M,
    harmonic_fill,
    is_underground,
    level_pads,
    _origin,
    plan_buildings,
    _prism,
    viewer_buildings,
)
from app.services.geo import BBoxMetrics, lonlat_to_m
from app.services.mesh import build_full_mesh
from tests.helpers import (
    Frame,
    london_bbox,
    london_building,
    london_dem,
    make_scene,
    METRES_PER_DEGREE,
    tags,
)
from app.render_profiles import MeshSettings

# A 200 m square patch near the equator, its south-west corner the origin;
# the DEM grid is 0.0001° (about 11 m).
F = Frame(10.0, 0.0)
SIZE_M = 0.0018 * METRES_PER_DEGREE
STEP_M = 0.0001 * METRES_PER_DEGREE
BBOX = F.bbox(0, 0, SIZE_M, SIZE_M)


def _grid(elevation, step=STEP_M):
    return F.dem(elevation, 0, 0, SIZE_M, SIZE_M, step)


def test_harmonic_fill_removes_a_bump_and_keeps_known_samples():
    xy = np.array([[x, y] for y in range(11) for x in range(11)], dtype=float)
    z = np.full(len(xy), 5.0)
    unknown = (np.abs(xy[:, 0] - 5) <= 2) & (np.abs(xy[:, 1] - 5) <= 2)
    z[unknown] = 30.0
    filled = harmonic_fill(xy, z, unknown)
    assert filled[unknown] == pytest.approx(5.0)
    assert filled[~unknown] == pytest.approx(z[~unknown])


def test_ground_is_rebuilt_under_buildings_and_never_raised():
    # Flat 10 m ground with a 30 m "surface model" bump where a building is.
    def surface(x, y):
        return 40.0 if 70 <= x <= 130 and 70 <= y <= 130 else 10.0

    building = F.area((80, 80, 120, 120), 1, building="yes", height=20)
    dem, stats, _plan = condition_dem_to_buildings(
        BBOX, _grid(surface), make_scene(building),
        MeshSettings(building_ground_margin_m=15.0), include_buildings=False,
    )
    assert stats["ground_rebuild"]["rebuilt_samples"] > 0
    assert stats["ground_rebuild"]["max_lowered_m"] == pytest.approx(30.0)
    assert max(point["elev"] for point in dem) == pytest.approx(10.0)


def test_rebuild_can_be_switched_off():
    dem = _grid(lambda x, y: 40.0 if 70 <= x <= 130 else 10.0)
    building = F.area((80, 80, 120, 120), 1, building="yes")
    result, stats, _plan = condition_dem_to_buildings(
        BBOX, dem, make_scene(building), MeshSettings(building_rebuild_ground=False),
        include_buildings=False,
    )
    assert "ground_rebuild" not in stats
    assert result == dem


def test_parts_join_their_outline_and_touching_buildings_stay_apart():
    outline = F.area((10, 10, 50, 50), 1, building="yes", height=10)
    part = F.area((10, 10, 30, 50), 2, building__part="yes", height=12)
    neighbour = F.area((50, 10, 90, 50), 3, building="yes", height=8)
    complexes, _entries = building_complexes(make_scene(outline, part, neighbour).features)
    assert sorted(item.members for item in complexes) == [[0, 1], [2]]


def test_building_relation_joins_members_that_do_not_overlap():
    first = F.area((10, 10, 40, 40), 1, building="yes")
    second = F.area((60, 10, 90, 40), 2, building="yes")
    for feature in (first, second):
        feature["properties"]["building_relation_ids"] = [7]
    complexes, _entries = building_complexes(make_scene(first, second).features)
    assert [item.members for item in complexes] == [[0, 1]]


def _slope(x, y):
    return 10.0 + 0.2 * x  # 20 % slope rising to the east


def test_single_building_on_a_slope_has_one_floor_and_a_foundation():
    building = F.area((60, 60, 140, 140), 1, building="yes", height=10)
    mesh, stats = build_full_mesh(
        BBOX, _grid(_slope), make_scene(building), include_terrain=False,
        render_defaults=MeshSettings(building_level_ground=False, building_rebuild_ground=False),
    )
    report = stats["buildings"]
    assert report["pads"] == 1 and report["foundations"] == 1
    # The floor is the median ground on the outline, here the centre (30 m).
    min_elev = 10.0
    floor = 30.0 - min_elev
    assert mesh.bounds[1][2] == pytest.approx(floor + 10.0, abs=0.3)
    # The foundation reaches the lowest ground under it (west edge, 22 m).
    assert mesh.bounds[0][2] == pytest.approx(22.0 - min_elev - FOUNDATION_EMBED_M, abs=0.3)
    assert report["max_foundation_m"] == pytest.approx(8.0, abs=0.3)
    assert len(mesh.split(only_watertight=False)) == 1
    assert mesh.is_watertight


def test_levelling_flattens_the_pad_and_blends_around_it():
    building = F.area((60, 60, 140, 140), 1, building="yes", height=10)
    dem, stats, plan = condition_dem_to_buildings(
        BBOX, _grid(_slope), make_scene(building),
        MeshSettings(building_pad_blend_m=20.0),
    )
    datum = plan.pads[0].datum_m
    assert datum == pytest.approx(30.0, abs=0.3)
    inside = [p for p in dem
              if 60 < F.xy(p)[0] < 140 and 60 < F.xy(p)[1] < 140]
    assert inside and all(p["elev"] == pytest.approx(datum) for p in inside)
    levelling = stats["building_pads"]["levelling"]
    assert levelling["blended_samples"] > 0
    assert levelling["max_cut_m"] > 0 and levelling["max_fill_m"] > 0
    far = [p for p in dem if F.xy(p)[0] < 20]
    assert all(p["elev"] == pytest.approx(_slope(F.xy(p)[0], 0)) for p in far)


def test_outline_covered_by_parts_is_not_drawn_at_its_height():
    # The parent says 100 m (spire included); its parts are 20 m and 40 m.
    outline = F.area((60, 60, 140, 140), 1, building="yes", height=100)
    low = F.area((60, 60, 100, 140), 2, building__part="yes", height=20)
    high = F.area((100, 60, 135, 140), 3, building__part="yes", height=40)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(outline, low, high),
        include_terrain=False,
    )
    assert stats["buildings"]["outlines_replaced_by_parts"] == 1
    assert mesh.bounds[1][2] == pytest.approx(40.0)
    assert stats["feature_decisions"]["omitted"]["building_outline_replaced_by_parts"] == 1


def test_elevated_parts_are_filled_down_to_what_is_below():
    outline = F.area((60, 60, 140, 140), 1, building="yes", height=30)
    base = F.area((60, 60, 100, 140), 2, building__part="yes", height=10)
    # Spans the base (gap 10 → 20 m) and open ground (gap 0 → 20 m).
    roof = F.area((60, 60, 140, 140), 3, building__part="yes",
                    height=30, min_height=20)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(outline, base, roof),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures="solid"),
    )
    assert stats["buildings"]["filled_elevated_parts"] == 1
    assert len(mesh.split(only_watertight=False)) == 1
    full = 80 * 80 * 30.0
    assert mesh.volume == pytest.approx(full, rel=0.02)


def test_filling_can_be_switched_off():
    part = F.area((60, 60, 140, 140), 1, building__part="yes",
                    height=30, min_height=20)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(part),
        include_terrain=False,
        render_defaults=MeshSettings(building_light_structures="as_mapped"),
    )
    assert stats["buildings"]["filled_elevated_parts"] == 0
    assert mesh.bounds[1][2] == pytest.approx(30.0)
    assert max(c.bounds[0][2] for c in mesh.split(only_watertight=False)) == pytest.approx(20.0)


def _two_buildings_in_a_relation(height_a=10, height_b=10):
    first = F.area((20, 60, 60, 140), 1, building="yes", height=height_a)
    second = F.area((140, 60, 180, 140), 2, building="yes", height=height_b)
    for feature in (first, second):
        feature["properties"]["building_relation_ids"] = [9]
    return first, second


def test_a_cluster_of_buildings_steps_with_steep_ground():
    plan = plan_buildings(
        BBOX, _grid(_slope), make_scene(*_two_buildings_in_a_relation()).features,
        MeshSettings(building_pad_max_relief_m=4.0),
    )
    assert plan.stats["stepped_complexes"] == 1
    datums = sorted(pad.datum_m for pad in plan.pads)
    assert datums == pytest.approx([18.0, 42.0], abs=0.3)


def test_relief_limit_counts_real_metres_under_exaggeration():
    plan = plan_buildings(
        BBOX, _grid(_slope), make_scene(*_two_buildings_in_a_relation()).features,
        MeshSettings(building_pad_max_relief_m=40.0, vertical_exaggeration=0.5),
    )
    # 32 m of model relief is 64 m of real relief: above 40 m, so it steps.
    assert plan.stats["stepped_complexes"] == 1


def test_one_building_with_parts_keeps_one_floor_on_steep_ground():
    outline = F.area((20, 60, 180, 140), 1, building="yes", height=10)
    west = F.area((20, 60, 100, 140), 2, building__part="yes", height=10)
    east = F.area((100, 60, 180, 140), 3, building__part="yes", height=10)
    plan = plan_buildings(BBOX, _grid(_slope), make_scene(outline, west, east).features,
                          MeshSettings(building_pad_max_relief_m=4.0))
    assert plan.stats["stepped_complexes"] == 0
    assert len(plan.pads) == 1


def test_level_pads_takes_the_lowest_datum_between_close_pads():
    dem = _grid(0.0)
    bbox = BBOX
    # Samples sit every 11.1 m; the column at 100.1 m lies in the 6 m gap,
    # within half a DEM cell of both footprints.
    first = F.area((20, 20, 97, 180), 1, building="yes")
    second = F.area((103, 20, 180, 180), 2, building="yes")
    plan = plan_buildings(bbox, dem, make_scene(first, second).features)
    plan.pads[0].datum_m, plan.pads[1].datum_m = 3.0, 5.0
    result, report = level_pads(bbox, dem, plan.pads, 0.0)
    gap = [p for p in result if abs(F.xy(p)[0] - 9 * STEP_M) < 1e-4 and 30 < F.xy(p)[1] < 170]
    assert gap and all(p["elev"] == pytest.approx(3.0) for p in gap)
    assert report["blended_samples"] == 0


# Thin parts: at scale 1 with a 2 mm minimum wall, the printable width is 2 m.
THIN = {"minimum_wall_mm": 2.0, "minimum_wall_m": 2.0}


def _circle(cx, cy, radius, segments=24):
    return [F.ll(cx + radius * np.cos(a), cy + radius * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, segments + 1)]


def _thin_build(*features, **defaults):
    return build_full_mesh(BBOX, _grid(0.0), make_scene(*features),
                           include_terrain=False, render_defaults=MeshSettings(**{**THIN, **defaults}))


def test_a_column_on_the_ground_keeps_its_mapped_width():
    # Touching the ground it is left as mapped, however thin.
    column = F.area(_circle(100, 100, 0.5), 1, building__part="yes", height=20)
    mesh, stats = _thin_build(column)
    assert stats["buildings"]["thin_parts"]["thickened"] == 0
    assert stats["buildings"]["thin_parts"]["kept_touching"] == 1
    assert mesh.extents[0] == pytest.approx(1.0, abs=0.05)


def test_a_floating_column_thinner_than_printable_is_thickened():
    column = F.area(_circle(100, 100, 0.5), 1, building__part="yes", height=20, min_height=5)
    mesh, stats = _thin_build(column)
    assert stats["buildings"]["thin_parts"]["thickened"] == 1
    assert stats["buildings"]["thin_parts"]["kept_touching"] == 0
    assert mesh.extents[0] == pytest.approx(2.0, abs=0.1)
    assert mesh.extents[1] == pytest.approx(2.0, abs=0.1)
    assert mesh.is_watertight


def test_thickening_can_be_switched_off():
    column = F.area(_circle(100, 100, 0.5), 1, building__part="yes", height=20, min_height=5)
    mesh, stats = _thin_build(column, building_thicken_thin_parts=False)
    assert stats["buildings"]["thin_parts"]["thickened"] == 0
    assert mesh.extents[0] == pytest.approx(1.0, abs=0.05)


def test_a_floating_thin_wall_part_keeps_its_length_and_gets_the_width():
    wall = F.area((80, 100, 120, 100.5), 1, building__part="yes", height=5, min_height=2)
    mesh, _stats = _thin_build(wall)
    assert mesh.extents[0] == pytest.approx(41.5, abs=0.1)
    assert mesh.extents[1] == pytest.approx(2.0, abs=0.05)


def test_merlons_on_a_wall_keep_their_mapped_shape():
    # Torre del Mangia crenellations: 0.5 m merlons, 1 m apart, on a wall.
    wall = F.area((60, 60, 100, 100), 1, building="yes", height=10)
    merlons = [F.area((60 + 1.5 * i, 99.5, 60.5 + 1.5 * i, 100), 2 + i,
                        building__part="yes", height=11, min_height=10) for i in range(4)]
    for merlon in merlons:
        merlon["properties"]["building_relation_ids"] = [7]
    wall["properties"]["building_relation_ids"] = [7]
    mesh, stats = _thin_build(wall, *merlons)
    thin = stats["buildings"]["thin_parts"]
    assert thin["thickened"] == thin["bridged"] == thin["anchored"] == 0
    assert thin["kept_touching"] == 5
    plain, _stats = _thin_build(wall)
    assert mesh.volume - plain.volume == pytest.approx(4 * 0.25, rel=0.02)


def test_thickened_columns_of_one_building_merge():
    columns = [F.area(_circle(80 + 1.8 * i, 100, 0.5), i, building__part="yes", height=10,
                        min_height=3) for i in range(5)]
    for column in columns:
        column["properties"]["building_relation_ids"] = [3]
    mesh, stats = _thin_build(*columns)
    assert stats["buildings"]["thin_parts"]["thickened"] == 5
    # One raised solid (beside the pad's foundation slabs).
    assert len([body for body in mesh.split(only_watertight=False) if body.bounds[1][2] > 1]) == 1


def test_a_thin_strip_left_beside_a_part_is_trimmed():
    # The ground part leaves a 40 x 20 m remainder plus a 0.5 m strip.
    outline = F.area((60, 60, 100, 100), 1, building="yes", height=10)
    part = F.area((60, 60, 99.5, 80), 2, building__part="yes", height=10)
    mesh, stats = _thin_build(outline, part)
    assert stats["buildings"]["thin_parts"]["trimmed"] == 1
    area = 40 * 40 - 0.5 * 20
    assert mesh.volume == pytest.approx(area * (10 + FOUNDATION_EMBED_M), rel=0.01)


def test_a_sliver_inside_the_patch_edge_is_dropped():
    building = F.area((199.8, 60, 260, 100), 1, building="yes", height=10)
    _mesh, stats = _thin_build(building)
    assert stats["buildings"]["thin_parts"]["dropped_thin"] == 1
    assert stats["building_meshes"] == 0


def test_a_courtyard_narrower_than_printable_is_filled_only_when_floating():
    ring = F.ring(60, 60, 100, 100)
    hole = F.ring(70, 70, 71, 90)
    building = F.area(ring, 1, building="yes", height=10)
    building["geometry"]["coordinates"].append(hole[::-1])
    mesh, stats = _thin_build(building)
    assert stats["buildings"]["thin_parts"]["holes_filled"] == 0
    assert mesh.volume == pytest.approx((40 * 40 - 20) * (10 + FOUNDATION_EMBED_M), rel=0.01)
    building["properties"]["tags"]["min_height"] = "4"
    mesh, stats = _thin_build(building)
    assert stats["buildings"]["thin_parts"]["holes_filled"] == 1
    assert mesh.volume == pytest.approx(40 * 40 * (6 + FOUNDATION_EMBED_M), rel=0.01)


def test_a_floating_thin_part_next_to_a_building_joins_it():
    building = F.area((60, 60, 100, 100), 1, building="yes", height=10)
    pillar = F.area(_circle(101.2, 80, 0.5), 2, building__part="yes", height=6, min_height=2)
    complexes, _entries = building_complexes(make_scene(building, pillar).features, thin_width_m=2.0)
    assert [item.members for item in complexes] == [[0, 1]]
    mesh, stats = _thin_build(building, pillar)
    assert stats["buildings"]["thin_parts"]["bridged"] == 1
    assert len([body for body in mesh.split(only_watertight=False) if body.bounds[1][2] > 1]) == 1


def test_parts_sharing_a_relation_without_an_outline_are_one_building():
    first = F.area((10, 10, 20, 20), 1, building__part="yes")
    second = F.area((40, 10, 50, 20), 2, building__part="yes")
    for feature in (first, second):
        feature["properties"]["building_relation_ids"] = [5]
    complexes, _entries = building_complexes(make_scene(first, second).features)
    assert [item.members for item in complexes] == [[0, 1]]


def test_a_floating_pilaster_near_a_wall_grows_into_the_wall_not_outward():
    wall = F.area((60, 60, 100, 100), 1, building="yes", height=10)
    # 0.005 m off the wall: floating, but anchored to it.
    pilaster = F.area((100.02, 78, 100.5, 82), 2, building__part="yes", height=14,
                        min_height=2)
    mesh, stats = _thin_build(wall, pilaster)
    assert stats["buildings"]["thin_parts"]["anchored"] == 1
    # Still sticks out its mapped 0.5 m, not the 2 m printable width.
    assert mesh.bounds[1][0] - mesh.bounds[0][0] == pytest.approx(40.5, abs=0.05)


def test_a_footprint_pinched_to_one_vertex_still_closes():
    # The hole touches the outline at (100, 80): valid, but pinched there.
    shell = [F.ll(x, y) for x, y in [(60, 60), (100, 60), (100, 100), (60, 100)]]
    hole = [F.ll(x, y) for x, y in [(100, 80), (80, 70), (80, 90)]]
    polygon = Polygon(shell, [hole])
    assert polygon.is_valid
    mesh = _prism(polygon, _origin(BBOX), 0.0, 10.0)
    for body in mesh.split(only_watertight=False):
        assert body.is_watertight and body.is_volume
    assert mesh.volume == pytest.approx(polygon.area * METRES_PER_DEGREE ** 2 * 10.0, rel=0.01)


def _decode(data):
    vertices = np.frombuffer(base64.b64decode(data["vertices"]), dtype="<f4").reshape(-1, 3)
    faces = np.frombuffer(base64.b64decode(data["faces"]), dtype="<u4").reshape(-1, 3)
    colours = np.frombuffer(base64.b64decode(data["face_colours"]), dtype="<u2")
    return vertices, faces, colours


def test_viewer_buildings_carry_walls_roofs_and_pads():
    dem = _grid(lambda x, y: 30.0)
    house = F.area((60, 60, 100, 80), 1, building="yes", height=10,
                     building__colour="white", roof__colour="#aa3322",
                     roof__shape="gabled", roof__height=4)
    # Overlapping part: fused, so no coplanar faces fight in the viewer.
    wing = F.area((80, 60, 120, 80), 2, building__part="yes", height=6)
    features = make_scene(house, wing).features
    plan = plan_buildings(BBOX, dem, features, {})
    data = viewer_buildings(BBOX, dem, plan, features, {})
    vertices, faces, colours = _decode(data)
    assert data["palette"][0] is None and {"white", "#aa3322"} <= set(data["palette"])
    assert len(colours) == len(faces) and colours.max() < len(data["palette"])
    # Absolute elevations: the pad at 30 m, the ridge 10 m above it.
    assert vertices[:, 2].max() == pytest.approx(40.0, abs=1e-3)
    assert [c["datum_m"] for c in data["complexes"]] == [pytest.approx(30.0)]
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    up = normals[:, 2] / np.linalg.norm(normals, axis=1) > 0.5
    roof = data["palette"].index("#aa3322")
    # The house's roof faces take roof:colour, its walls building:colour.
    assert (colours[up] == roof).any()
    assert not (colours[~up] == roof).any()


def test_underground_buildings_are_not_drawn():
    assert is_underground({"location": "underground"})
    assert is_underground({"layer": "-1"})
    assert not is_underground({"layer": "-1", "height": "5"})
    assert not is_underground({"layer": "1"})
    station = F.area((60, 60, 100, 100), 1, building="train_station",
                       location="underground", height=8)
    mesh, stats = build_full_mesh(BBOX, _grid(0.0), make_scene(station),
                                  include_terrain=False)
    assert stats["building_meshes"] == 0
    assert stats["buildings"]["underground_buildings"] == 1
    assert stats["feature_decisions"]["omitted"]["building_underground"] == 1


# Light structures: a colonnade (columns plus an entablature resting on them)
# and a building=roof canopy.
def _colonnade():
    outline = F.area((60, 90, 140, 110), 1, building="yes", height=20)
    entablature = F.area((60, 90, 140, 110), 2, building__part="yes",
                           height=20, min_height=16)
    columns = [F.area((62 + 10 * i, 98, 64 + 10 * i, 102), 10 + i,
                        building__part="yes", height=16) for i in range(8)]
    return outline, entablature, *columns


def test_open_structures_rest_on_their_columns():
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(*_colonnade()),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures="open"),
    )
    light = stats["buildings"]["light_structures"]
    assert light["resting_on_parts"] == 1 and light["posts"] == 0
    # Entablature (80 x 20 x 4) plus eight 2 x 4 x 16 columns, plus foundations.
    expected = 80 * 20 * 4 + 8 * 2 * 4 * 16
    assert mesh.volume == pytest.approx(expected, rel=0.03)
    assert len(mesh.split(only_watertight=False)) == 1


def test_solid_structures_fill_the_colonnade():
    mesh, _stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(*_colonnade()),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures="solid"),
    )
    assert mesh.volume == pytest.approx(80 * 20 * (20 + FOUNDATION_EMBED_M), rel=0.01)


def test_an_open_canopy_stands_on_posts():
    canopy = F.area((60, 60, 100, 90), 1, building="roof", height=6)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(canopy), include_terrain=False,
        render_defaults=MeshSettings(building_light_structures="open", building_post_spacing_m=15.0),
    )
    light = stats["buildings"]["light_structures"]
    assert light["canopies"] == 1 and light["on_posts"] == 1
    # Corners plus posts every 15 m or less on the 40 x 30 m outline.
    assert light["posts"] >= 4 + 2 + 2
    # A 1 m slab at the top, open below except the posts.
    assert mesh.bounds[1][2] == pytest.approx(6.0)
    slab = 40 * 30 * 1.0
    assert slab < mesh.volume < slab + light["posts"] * 0.3 * 0.3 * 5.0 + 40 * 30 * FOUNDATION_EMBED_M + 1
    assert len(mesh.split(only_watertight=False)) == 1


def test_a_canopy_stays_solid_in_solid_mode_and_stands_on_posts_as_mapped():
    canopy = F.area((60, 60, 100, 90), 1, building="roof", height=6)
    solid, _stats = build_full_mesh(BBOX, _grid(0.0), make_scene(canopy),
                                    include_terrain=False,
                                    render_defaults=MeshSettings(building_light_structures="solid"))
    assert solid.volume == pytest.approx(40 * 30 * (6 + FOUNDATION_EMBED_M), rel=0.01)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(canopy), include_terrain=False,
        render_defaults=MeshSettings(building_light_structures="as_mapped"),
    )
    light = stats["buildings"]["light_structures"]
    assert light["on_posts"] == 1 and light["posts"] >= 4 and light["canopies_attached"] == 0
    assert len(mesh.split(only_watertight=False)) == 1


@pytest.mark.parametrize("light", ["as_mapped", "open"])
@pytest.mark.parametrize("gap, attached", [(0.0, 2), (3.0, 0)])
def test_a_canopy_touching_a_building_hangs_from_it(light, gap, attached):
    # A shop, a fuel-station roof against it and a second roof against that.
    shop = F.area((60, 60, 80, 90), 1, building="retail", height=6)
    near = F.area((80 + gap, 60, 100, 90), 2, building="roof", height=5)
    far = F.area((100, 60, 120, 90), 3, building="roof", height=5)
    _mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(shop, near, far),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures=light),
    )
    report = stats["buildings"]["light_structures"]
    assert report["canopies"] == 2 and report["canopies_attached"] == attached
    assert report["on_posts"] == 2 - attached
    assert (report["posts"] == 0) == (attached == 2)


def test_a_canopy_above_a_low_wall_top_does_not_hang_from_it():
    shed = F.area((60, 60, 80, 90), 1, building="shed", height=2)
    canopy = F.area((80, 60, 100, 90), 2, building="roof", height=6)
    _mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(shed, canopy),
        include_terrain=False, render_defaults=MeshSettings(),
    )
    assert stats["buildings"]["light_structures"]["on_posts"] == 1


def test_an_open_outline_remainder_stops_under_raised_parts():
    # Parts cover under 75 % of the outline, so its remainder is drawn; open,
    # it must not fill the space under the raised gallery.
    outline = F.area((60, 60, 140, 100), 1, building="yes", height=12)
    block = F.area((60, 60, 100, 100), 2, building__part="yes", height=12)
    gallery = F.area((100, 60, 115, 100), 3, building__part="yes", height=12, min_height=8)
    columns = [F.area((105, 62 + 12 * i, 107, 64 + 12 * i), 4 + i, building__part="yes", height=8)
               for i in range(3)]
    mesh, _stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(outline, block, gallery, *columns),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures="open"),
    )
    expected = (40 * 40 * 12 + 15 * 40 * 4 + 3 * 2 * 2 * 8   # block, gallery, columns
                + 25 * 40 * 12)                              # remainder east of the gallery
    assert mesh.volume == pytest.approx(expected, rel=0.03)


def test_an_outline_tagged_part_no_is_still_replaced_by_its_parts():
    # Pisa's Baptistery: the 55 m outline says building:part=no.
    outline = F.area((60, 60, 140, 140), 1, building="chapel", building__part="no",
                     height=55)
    part = F.area((60, 60, 140, 140), 2, building__part="yes", height=30)
    mesh, stats = build_full_mesh(
        BBOX, _grid(0.0), make_scene(outline, part),
        include_terrain=False,
    )
    assert stats["buildings"]["outlines_replaced_by_parts"] == 1
    assert mesh.bounds[1][2] == pytest.approx(30.0)


def test_building_parts_replace_intersecting_parent_outline():
    parent = london_building()
    parent["properties"]["tags"] = {"building": "yes", "height": "20"}
    part = london_building()
    part["properties"]["osm_id"] = 43
    part["properties"]["tags"] = {"building:part": "yes", "height": "10"}

    mesh, stats = build_full_mesh(
        london_bbox(),
        london_dem(),
        make_scene(parent, part),
        include_terrain=False,
    )

    assert stats["building_meshes"] == 1
    assert stats["feature_decisions"]["source_building_parts"] == 1
    assert (
        stats["feature_decisions"]["omitted"][
            "building_outline_replaced_by_parts"
        ]
        == 1
    )


def test_building_part_touching_parent_boundary_does_not_replace_outline():
    parent = london_building()
    parent["properties"]["tags"] = {"building": "yes", "height": "20"}
    part = london_building()
    part["properties"]["osm_id"] = 43
    part["properties"]["tags"] = {"building:part": "yes", "height": "10"}
    part["geometry"]["coordinates"][0] = [
        [-0.12745, 51.50075], [-0.12740, 51.50075],
        [-0.12740, 51.50085], [-0.12745, 51.50085],
        [-0.12745, 51.50075],
    ]

    mesh, stats = build_full_mesh(
        london_bbox(),
        london_dem(),
        make_scene(parent, part),
        include_terrain=False,
    )

    assert stats["building_meshes"] == 2
    assert "building_outline_replaced_by_parts" not in (
        stats["feature_decisions"]["omitted"]
    )


def test_partial_building_part_only_replaces_covered_parent_area():
    parent = london_building()
    parent["properties"]["tags"] = {"building": "yes", "height": "20"}
    part = london_building()
    part["properties"]["osm_id"] = 43
    part["properties"]["tags"] = {"building:part": "yes", "height": "10"}
    part["geometry"]["coordinates"][0] = [
        [-0.12750, 51.50075], [-0.12745, 51.50075],
        [-0.12745, 51.50085], [-0.12750, 51.50085],
        [-0.12750, 51.50075],
    ]

    mesh, stats = build_full_mesh(
        london_bbox(),
        london_dem(),
        make_scene(parent, part),
        include_terrain=False,
    )

    assert stats["buildings"]["volumes"] == 2
    assert stats["feature_decisions"]["repaired"][
        "building_outline_uncovered_remainder"
    ] == 1
    assert "building_outline_replaced_by_parts" not in (
        stats["feature_decisions"]["omitted"]
    )
    assert mesh.is_watertight


def test_multipolygon_building_is_extruded():
    feature = london_building()
    ring = feature["geometry"]["coordinates"][0]
    feature["geometry"] = {
        "type": "MultiPolygon",
        "coordinates": [[ring]],
    }

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_terrain=False,
    )

    assert not mesh.is_empty
    assert stats["building_meshes"] == 1
    assert mesh.is_watertight


def test_dual_tagged_building_part_is_not_suppressed_by_itself():
    feature = london_building()
    feature["properties"]["tags"]["building:part"] = "yes"

    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_terrain=False,
    )

    assert stats["building_meshes"] == 1


def test_building_crossing_patch_is_cropped():
    feature = london_building()
    feature["geometry"]["coordinates"] = [[
        [-0.1277, 51.50075], [-0.12745, 51.50075],
        [-0.12745, 51.50085], [-0.1277, 51.50085],
        [-0.1277, 51.50075],
    ]]
    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature), include_roads=False
    )

    assert stats["building_meshes"] == 1
    assert mesh.bounds[0][0] >= -london_bbox().width_m / 2 - 1e-6
    assert mesh.bounds[1][0] <= london_bbox().width_m / 2 + 1e-6


def test_concave_building_remains_watertight_after_crop():
    feature = london_building()
    feature["geometry"]["coordinates"] = [[
        [-0.12758, 51.50072], [-0.12742, 51.50072],
        [-0.12742, 51.50088], [-0.12750, 51.50082],
        [-0.12758, 51.50088], [-0.12758, 51.50072],
    ]]
    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature), include_terrain=False
    )
    assert stats["building_meshes"] == 1
    assert mesh.is_watertight
    top_triangles = []
    for face in mesh.faces:
        first, second, third = mesh.vertices[face]
        normal_z = (
            (second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0])
        )
        if normal_z > 1e-8:
            top_triangles.append(Polygon([
                (first[0], first[1]),
                (second[0], second[1]),
                (third[0], third[1]),
            ]))
    bbox = london_bbox()
    origin = ((bbox.west + bbox.east) / 2, (bbox.south + bbox.north) / 2)
    footprint = Polygon([
        lonlat_to_m(lon, lat, origin)
        for lon, lat in feature["geometry"]["coordinates"][0]
    ])
    assert footprint.difference(unary_union(top_triangles)).area < 1e-8



def test_elevated_part_with_a_vertex_on_its_support_box_edge():
    # Mapped footprints (OSM, Tuscany): a small part over the corner of the
    # one below. Its vertex on the support's top edge, where the support's
    # box cuts it, made the clip to that box an invalid polygon, and the
    # overlay with the support raised a TopologyException that failed the
    # whole export.
    support = [
        (11.3321957, 43.3182589), (11.3321868, 43.3182638), (11.33218, 43.3182677),
        (11.3321714, 43.3182725), (11.3321646, 43.3182762), (11.3321588, 43.3182795),
        (11.3321652, 43.3182856), (11.3321735, 43.3182935), (11.3321838, 43.3183032),
        (11.3321933, 43.3183122), (11.3322006, 43.3183191), (11.3322083, 43.3183148),
        (11.3322144, 43.3183114), (11.3322229, 43.3183066), (11.3322288, 43.3183033),
        (11.3322375, 43.3182985), (11.3322318, 43.3182931), (11.3322218, 43.3182836),
        (11.3322117, 43.318274), (11.3322021, 43.3182649), (11.3321957, 43.3182589),
    ]
    raised = [
        (11.3322006, 43.3183191), (11.3321933, 43.3183122), (11.3321906, 43.3183138),
        (11.3321999, 43.3183227), (11.3322104, 43.3183168), (11.3322083, 43.3183148),
        (11.3322006, 43.3183191),
    ]

    def area(ring, **tag_values):
        return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"tags": tags(**tag_values)}}

    outline = list(unary_union([Polygon(support), Polygon(raised)]).exterior.coords)

    west, south, east, north = 11.3320, 43.3181, 11.3324, 43.3185
    dem = [{"lon": lon, "lat": lat, "elev": 0.0}
           for lon, lat in ((west, south), (east, south), (east, north), (west, north))]
    mesh, stats = build_full_mesh(
        BBoxMetrics.from_bbox(west, south, east, north, "high"), dem,
        make_scene(area(outline, building="yes", height=20),
                   area(support, building__part="yes", height=10),
                   area(raised, building__part="yes", height=20, min_height=15)),
        include_terrain=False, render_defaults=MeshSettings(building_light_structures="solid"),
    )
    assert stats["buildings"]["filled_elevated_parts"] == 1
    assert mesh.bounds[1][2] == pytest.approx(20.0)
