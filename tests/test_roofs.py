"""Roof shapes from roof:* tags."""
import math

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from app.render_profiles import MeshSettings
from app.services.mesh import build_full_mesh
from app.services.solids import _close_terrain_surface, _surface_boundary_edges
from app.services.roofs import (SUPPORTED, roof_height, roof_model,
                                roof_shape, roof_surface)
from tests.helpers import METRES_PER_DEGREE, Frame, make_scene

# A 200 m square patch near the equator, its south-west corner the origin.
F = Frame(10.0, 0.0)
SIZE_M = 0.0018 * METRES_PER_DEGREE
BBOX = F.bbox(0, 0, SIZE_M, SIZE_M)


def _build(*features, **defaults):
    flat = F.dem(0.0, 0, 0, SIZE_M, SIZE_M, 0.0001 * METRES_PER_DEGREE)
    return build_full_mesh(BBOX, flat, make_scene(*features),
                           include_terrain=False, render_defaults=MeshSettings(**defaults) if defaults else None)


def _solid(model, clip):
    vertices, faces = roof_surface(model, clip)
    mesh = _close_terrain_surface(vertices, faces, _surface_boundary_edges(faces), -1.0)
    mesh.merge_vertices()
    mesh.fix_normals()
    return mesh


FOOTPRINTS = {
    "rectangle": affinity.rotate(box(0, 0, 30, 12), 25, origin=(0, 0)),
    "l_shape": Polygon([(0, 0), (30, 0), (30, 10), (10, 10), (10, 25), (0, 25)]),
    "courtyard": box(0, 0, 40, 40).difference(box(12, 12, 28, 28)),
    "circle": Point(0, 0).buffer(10, 16),
}


@pytest.mark.parametrize("footprint", sorted(FOOTPRINTS))
@pytest.mark.parametrize("shape", sorted(SUPPORTED))
def test_every_shape_closes_into_a_solid_reaching_its_height(shape, footprint):
    polygon = FOOTPRINTS[footprint]
    model = roof_model(shape, {}, polygon, 6.0, 1.0)
    mesh = _solid(model, polygon)
    assert mesh.is_watertight and mesh.is_volume
    # Ridges on irregular footprints come from offset rings: within 5 %.
    assert 0.95 * 6.0 <= mesh.bounds[1][2] <= 6.0 + 1e-9
    assert mesh.bounds[0][2] == pytest.approx(-1.0)


def test_gabled_roof_volume_and_ridge_along_the_long_side():
    # 80 m east-west by 20 m: the ridge runs east-west at the centre line.
    building = F.area((60, 90, 140, 110), 1, building="yes", height=16,
                        roof__shape="gabled", roof__height=6)
    mesh, stats = _build(building)
    area = 80.0 * 20.0
    assert mesh.volume == pytest.approx(area * (10.0 + 3.0), rel=0.01)
    assert mesh.bounds[1][2] == pytest.approx(16.0)
    top = mesh.vertices[np.isclose(mesh.vertices[:, 2], 16.0)]
    assert np.ptp(top[:, 0]) == pytest.approx(80.0, rel=0.01)
    assert np.ptp(top[:, 1]) == pytest.approx(0.0, abs=1e-6)
    assert stats["buildings"]["roofs"]["shapes"] == {"gabled": 1}
    assert stats["buildings"]["roofs"]["height_sources"] == {"roof:height": 1}


def test_orientation_across_turns_the_ridge():
    building = F.area((60, 90, 140, 110), 1, building="yes", height=16,
                        roof__shape="gabled", roof__height=6, roof__orientation="across")
    mesh, _stats = _build(building)
    top = mesh.vertices[np.isclose(mesh.vertices[:, 2], 16.0)]
    assert np.ptp(top[:, 0]) == pytest.approx(0.0, abs=1e-6)
    assert np.ptp(top[:, 1]) == pytest.approx(20.0, rel=0.01)


def test_skillion_slopes_down_towards_its_direction():
    building = F.area((60, 60, 140, 140), 1, building="yes", height=12,
                        roof__shape="skillion", roof__height=4, roof__direction="E")
    mesh, _stats = _build(building)
    vertices = mesh.vertices
    west = vertices[vertices[:, 0] < vertices[:, 0].min() + 0.5]
    east = vertices[vertices[:, 0] > vertices[:, 0].max() - 0.5]
    assert west[:, 2].max() == pytest.approx(12.0)
    assert east[:, 2].max() == pytest.approx(8.0)


def test_roof_angle_sets_the_height_from_the_half_width():
    building = F.area((60, 90, 140, 110), 1, building="yes", height=20,
                        roof__shape="gabled", roof__angle=45)
    mesh, stats = _build(building)
    # Half width 10 m at 45 degrees: a 10 m roof, so walls of 10 m.
    eaves = mesh.vertices[np.isclose(mesh.vertices[:, 1], mesh.vertices[:, 1].min())]
    assert eaves[:, 2].max() == pytest.approx(10.0, abs=0.05)
    assert stats["buildings"]["roofs"]["height_sources"] == {"roof:angle": 1}


def test_roof_sits_on_top_of_building_levels():
    # building:levels counts floors below the roof: 3 x 3.5 m walls, then the roof.
    building = F.area((60, 90, 140, 110), 1, building="yes", building__levels=3,
                        roof__shape="gabled", roof__height=5)
    mesh, stats = _build(building)
    assert mesh.bounds[1][2] == pytest.approx(10.5 + 5.0)
    assert stats["buildings"]["roofs"]["above_levels"] == 1


def test_roof_sits_on_top_of_a_default_height():
    # No height tag: the 6 m fallback is the walls, so a wide hipped roof
    # (30 degrees over a 10 m half width, about 5.8 m) is not carved out of it.
    building = F.area((60, 90, 140, 110), 1, building="yes", roof__shape="hipped")
    mesh, stats = _build(building)
    assert mesh.bounds[1][2] > 6.0 + 2.0
    assert stats["buildings"]["roofs"]["above_levels"] == 1


def test_roof_sits_on_top_of_a_type_height_but_not_a_canopy():
    house = F.area((60, 90, 140, 110), 1, building="house", roof__shape="hipped")
    mesh, stats = _build(house)
    assert mesh.bounds[1][2] > 5.5 + 2.0
    assert stats["buildings"]["roofs"]["above_levels"] == 1
    # building=roof is a slab under its roof: the 4.5 m stays the total.
    canopy = F.area((60, 90, 140, 110), 1, building="roof", roof__shape="gabled")
    mesh, stats = _build(canopy, typology_heights_m={"roof": 4.5})
    assert mesh.bounds[1][2] == pytest.approx(4.5)
    assert stats["buildings"]["roofs"]["above_levels"] == 0


def test_dome_part_on_a_drum():
    # The drum's top part: walls 60 -> 77 m, dome 77 -> 110 m.
    drum = F.area((80, 80, 120, 120), 1, building__part="yes", height=110,
                    min_height=60, roof__shape="dome", roof__height=33)
    built, stats = _build(drum, building_light_structures="as_mapped")
    # Unfilled, the part floats above its pad's foundation.
    mesh = max(built.split(only_watertight=False), key=lambda part: part.bounds[1][2])
    assert mesh.bounds[1][2] == pytest.approx(110.0)
    assert mesh.bounds[0][2] == pytest.approx(60.0)
    assert mesh.is_watertight
    # A dome over a square holds between a cone's volume and the square's prism.
    walls = 40.0 * 40.0 * 17.0
    assert walls + 40 * 40 * 33 / 3 < mesh.volume < walls + 40 * 40 * 33
    assert stats["buildings"]["roofs"]["shapes"] == {"dome": 1}


def test_roof_height_is_clamped_to_the_volume():
    building = F.area((60, 90, 140, 110), 1, building="yes", height=4,
                        roof__shape="gabled", roof__height=9)
    mesh, _stats = _build(building)
    assert mesh.bounds[1][2] == pytest.approx(4.0)
    # All roof: the eaves come down to the ground (plus the 0.1 m foundation).
    assert mesh.volume == pytest.approx(80 * 20 * (2.0 + 0.1), rel=0.01)


def test_unsupported_shapes_draw_flat_and_are_counted():
    building = F.area((60, 90, 140, 110), 1, building="yes", height=10,
                        roof__shape="butterfly")
    mesh, stats = _build(building)
    assert mesh.volume == pytest.approx(80 * 20 * 10.0, rel=0.01)
    assert stats["buildings"]["roofs"]["unsupported_shapes"] == {"butterfly": 1}


def test_roofs_can_be_switched_off():
    building = F.area((60, 90, 140, 110), 1, building="yes", height=16,
                        roof__shape="gabled", roof__height=6)
    mesh, stats = _build(building, building_roofs=False)
    assert mesh.volume == pytest.approx(80 * 20 * 16.0, rel=0.01)
    assert stats["buildings"]["roofs"]["shapes"] == {}


def test_a_clipped_building_keeps_its_ridge():
    # Runs past the east edge of the patch (200 m): the ridge stays on the
    # full building's centre line, not the visible piece's.
    building = F.area((150, 90, 250, 130), 1, building="yes", height=10,
                        roof__shape="gabled", roof__height=4, roof__orientation="across")
    mesh, _stats = _build(building)
    top = mesh.vertices[np.isclose(mesh.vertices[:, 2], 10.0)]
    # Across orientation: ridge runs north-south at x = 200 m, the patch edge.
    assert len(top) and np.allclose(top[:, 0], mesh.bounds[1][0], atol=0.2)


@pytest.mark.parametrize("shape", ["gabled", "half-hipped"])
def test_a_gabled_courtyard_building_has_a_ridge_along_each_wing(shape):
    # Pisa's Camposanto: 12 m wings round a courtyard.
    polygon = FOOTPRINTS["courtyard"]
    height, source = roof_height(shape, {}, polygon, 100.0, 3.0)
    # The default pitch is measured from the wing's half width, not the block's.
    assert source == "shape_default"
    assert height == pytest.approx(math.tan(math.radians(30)) * 6.0, rel=0.01)
    vertices, _faces = roof_surface(roof_model(shape, {}, polygon, 3.0, 1.0), polygon)
    vertices = np.asarray(vertices)
    eaves = [z for x, y, z in vertices if polygon.boundary.distance(Point(x, y)) < 1e-6]
    assert max(eaves) == pytest.approx(0.0, abs=1e-9)
    # Offset rings stop just short of the ridge: within 5 %. The ridge is a
    # ring round the courtyard, its corners midway across the wings.
    top = vertices[vertices[:, 2] >= 0.95 * 3.0]
    for x, y in ((6, 6), (34, 6), (34, 34), (6, 34)):
        assert min(math.dist((x, y), p) for p in top[:, :2]) < 1.0
    assert all(polygon.boundary.distance(Point(x, y)) == pytest.approx(6.0, abs=0.3)
               for x, y, _z in top)


def test_an_l_shaped_gabled_building_has_no_ridge_off_its_wings():
    polygon = FOOTPRINTS["l_shape"]
    vertices, _faces = roof_surface(roof_model("gabled", {}, polygon, 5.0, 1.0), polygon)
    vertices = np.asarray(vertices)
    # Both wings are 10 m wide: the roof is 5 m high along their centre lines.
    top = vertices[vertices[:, 2] >= 0.95 * 5.0]
    assert len(top)
    assert all(polygon.boundary.distance(Point(x, y)) == pytest.approx(5.0, abs=0.3)
               for x, y, _z in top)


def test_shape_aliases_and_defaults():
    assert roof_shape({"roof:shape": "half_hipped"}) == ("half-hipped", None)
    assert roof_shape({"roof:shape": "Flat"}) == ("flat", None)
    assert roof_shape({}) == ("flat", None)
    polygon = box(0, 0, 20, 10)
    height, source = roof_height("gabled", {}, polygon, 100.0, 3.0)
    assert source == "shape_default"
    assert height == pytest.approx(math.tan(math.radians(30)) * 5.0)
    assert roof_height("gabled", {"roof:levels": "2"}, polygon, 100.0, 3.0) == (6.0, "roof:levels")


def test_a_volume_that_is_all_roof_closes_without_walls():
    # Mapped 4.5 m roof on a 4 m tall part: clamped, the eaves sit on its bottom.
    part = F.area((60, 90, 140, 110), 1, building__part="yes", height=21, min_height=17,
                    roof__shape="gabled", roof__height=4.5)
    built, stats = _build(part, building_light_structures="as_mapped")
    roof = max(built.split(only_watertight=False), key=lambda piece: piece.bounds[1][2])
    assert stats["buildings"]["roofs"]["flat_fallbacks"] == 0
    assert roof.is_watertight and roof.is_volume
    assert roof.volume == pytest.approx(80 * 20 * 2.0, rel=0.01)
