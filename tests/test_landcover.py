"""Land-cover classes, overlap precedence and the terrain material choice."""
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from app.render_profiles import DEFAULT_LANDCOVER_CLASSES, RenderProfile
from app.services.landcover import inset_geometries, landcover_class, patch_outline, plan_landcover
from app.services.mesh import build_full_mesh
from app.services.parts import LANDCOVER_PARTS, PART_COLORS
from app.services.scene import semantic_rule
from tests.helpers import london_bbox, london_dem, make_scene
from app.render_profiles import MeshSettings

# A 0.01° square patch near the equator (about 1.1 km a side).
OUTLINE = box(0.0, 0.0, 0.01, 0.01)


def _area(tags, west, south, east, north):
    return {"type": "Feature", "properties": {"tags": tags},
            "geometry": box(west, south, east, north).__geo_interface__}


@pytest.mark.parametrize("tags, expected", [
    ({"natural": "wood"}, "wood"),
    ({"landuse": "forest"}, "forest"),
    ({"natural": "heath"}, "heath"),
    ({"leisure": "park"}, "park"),
    ({"landuse": "meadow"}, "meadow"),
    ({"leisure": "pitch"}, "pitch"),
    ({"landuse": "vineyard"}, "vineyard"),
    ({"natural": "beach"}, "beach"),
    ({"amenity": "grave_yard"}, "grave_yard"),
    ({"landuse": "cemetery"}, "cemetery"),
    ({"landuse": "industrial"}, "industrial"),
    # The more specific class wins on a feature carrying two.
    ({"landuse": "forest", "leisure": "park"}, "forest"),
    ({"landuse": "grass", "leisure": "garden"}, "garden"),
    ({"landuse": "reservoir"}, None),
    ({"natural": "tree_row"}, None),
    # A key only counts with its own values: natural=park is not a park.
    ({"natural": "park"}, None),
])
def test_landcover_classes(tags, expected):
    assert landcover_class(tags) == expected


def test_leisure_areas_are_landcover_in_the_scene_registry():
    assert semantic_rule({"leisure": "park"}).family == "landcover"
    assert semantic_rule({"amenity": "grave_yard"}).family == "landcover"
    assert semantic_rule({"leisure": "marina"}).family == "other"


def test_specific_class_wins_where_areas_overlap():
    scene = make_scene(
        _area({"landuse": "residential"}, 0.0, 0.0, 0.01, 0.01),
        _area({"leisure": "park"}, 0.002, 0.002, 0.006, 0.006),
        _area({"natural": "wood"}, 0.004, 0.004, 0.008, 0.008),
    )
    plan = plan_landcover(scene, OUTLINE, RenderProfile())
    classes = plan.stats["classes_m2"]
    wood, park, built = classes["wood"], classes["park"], classes["residential"]
    # Wood keeps its whole square; the park loses the quarter under it.
    assert park == pytest.approx(wood * 0.75, rel=1e-3)
    assert built + park + wood == pytest.approx(plan.stats["visible_ground_m2"], rel=1e-3)


def test_auto_picks_largest_material_and_unmapped_ground_competes():
    city = make_scene(
        _area({"landuse": "residential"}, 0.0, 0.0, 0.01, 0.007),
        _area({"leisure": "park"}, 0.0, 0.007, 0.01, 0.01),
    )
    plan = plan_landcover(city, OUTLINE, RenderProfile())
    assert plan.terrain_material == "urban"
    assert set(plan.insets()) == {"grass"}

    # Woods on 30 %, nothing mapped on the rest: the terrain stays plain.
    rural = make_scene(_area({"natural": "wood"}, 0.0, 0.0, 0.003, 0.01))
    plan = plan_landcover(rural, OUTLINE, RenderProfile())
    assert plan.terrain_material == "plain"
    assert set(plan.insets()) == {"woods"}
    assert plan.stats["coverage_share"]["woods"] == pytest.approx(0.3, rel=1e-3)


def test_coverage_counts_only_visible_ground():
    # Built-up is 60 % of the patch, but buildings cover most of it.
    scene = make_scene(
        _area({"landuse": "residential"}, 0.0, 0.0, 0.006, 0.01),
        _area({"landuse": "farmland"}, 0.006, 0.0, 0.01, 0.01),
    )
    covered = box(0.0, 0.0, 0.005, 0.01)
    plan = plan_landcover(scene, OUTLINE, RenderProfile(), covered=covered)
    assert plan.terrain_material == "field"
    assert plan.stats["coverage_share"]["field"] == pytest.approx(0.8, rel=1e-3)


def test_fixed_terrain_material_and_classes_off():
    scene = make_scene(
        _area({"landuse": "residential"}, 0.0, 0.0, 0.01, 0.007),
        _area({"natural": "wood"}, 0.0, 0.007, 0.01, 0.01),
    )
    profile = RenderProfile(landcover={"terrain_material": "plain",
                                       "classes": {"residential": "off"}})
    plan = plan_landcover(scene, OUTLINE, profile)
    assert plan.terrain_material == "plain"
    assert set(plan.regions) == {"woods"}
    assert plan.stats["coverage_m2"]["plain"] > plan.stats["coverage_m2"]["woods"]


def test_materials_are_the_owners_and_any_class_can_use_any():
    classes = {name: "green" for name in DEFAULT_LANDCOVER_CLASSES}
    profile = RenderProfile(printer={"filament_slots": 3}, landcover={
        "materials": {"green": {"color": "#00ff00"}, "stone": {"color": "#888888", "extruder": 3}},
        "classes": classes | {"cemetery": "stone", "residential": "stone", "beach": "off"},
        "terrain_material": "stone",
    })
    scene = make_scene(
        _area({"landuse": "cemetery"}, 0.0, 0.0, 0.005, 0.01),
        _area({"leisure": "park"}, 0.005, 0.0, 0.01, 0.01),
    )
    plan = plan_landcover(scene, OUTLINE, profile)
    assert set(plan.regions) == {"stone", "green"}
    assert plan.terrain_material == "stone"
    assert set(plan.insets()) == {"green"}


@pytest.mark.parametrize("landcover", [
    {"classes": {"jungle": "woods"}},
    {"classes": {"built_up": "urban"}},
    {"classes": {"woods": "moss"}},
    {"terrain_material": "moss"},
    {"materials": {"off": {"color": "#000000"}}, "classes": {}},
    {"materials": {"a": {"color": "green"}}},
    # Removing a material another class still uses.
    {"materials": {"grass": {"color": "#00ff00"}}},
])
def test_bad_landcover_settings_are_rejected(landcover):
    with pytest.raises(ValueError):
        RenderProfile(landcover=landcover)


def test_patch_outline_rotates_with_the_patch():
    patch = SimpleNamespace(center=SimpleNamespace(lon=10.0, lat=0.0),
                            width_m=200.0, height_m=100.0, rotation_deg=90.0,
                            shape="rectangle")
    rotated = patch_outline(patch)
    west, south, east, north = rotated.bounds
    # Turned a quarter, the long side runs north-south.
    assert (north - south) > (east - west) * 1.9
    west, south, east, north = patch_outline(patch, rotated=False).bounds
    assert (east - west) > (north - south) * 1.9


def test_insets_drop_pieces_narrower_than_printable_and_keep_off_buildings():
    # A wood with a 0.5 m wide tail; the printable width is 2 m.
    scene = make_scene(
        _area({"natural": "wood"}, 0.0, 0.0, 0.002, 0.002),
        _area({"natural": "wood"}, 0.002, 0.0, 0.004, 0.0000045),
    )
    plan = plan_landcover(scene, OUTLINE, RenderProfile())
    building = box(0.0, 0.0, 0.0005, 0.0005)
    insets, report = inset_geometries(plan, RenderProfile(), buildings=building,
                                      minimum_width_m=2.0, building_gap_m=1.0)
    wood = insets["landcover_01"]
    assert report["materials"]["woods"]["pieces"] == 1
    assert report["dropped_narrow_m2"] == pytest.approx(0.5 * 222.6, rel=0.05)
    # The building, grown by the gap, is kept clear.
    assert wood.intersection(building.buffer(0.000008)).area == 0
    assert wood.bounds[2] == pytest.approx(0.002, abs=1e-7)


def test_landcover_inset_is_flush_thin_and_fills_its_hole():
    inset = box(-0.1276, 51.5007, -0.12752, 51.5009)
    defaults = MeshSettings(landcover_insets={LANDCOVER_PARTS[0]: inset}, landcover_depth_m=0.3, base_thickness_m=2.0)
    plain, _ = build_full_mesh(london_bbox(), london_dem(), make_scene(),
                               surface_depth_mode="fixed", surface_depth_m=2.0,
                               render_defaults=MeshSettings(base_thickness_m=2.0))
    mesh, _ = build_full_mesh(london_bbox(), london_dem(), make_scene(),
                              surface_depth_mode="fixed", surface_depth_m=2.0,
                              render_defaults=defaults)
    colours = np.asarray(mesh.visual.face_colors)
    part_faces = np.flatnonzero(np.all(colours == PART_COLORS[LANDCOVER_PARTS[0]], axis=1))
    part = mesh.submesh([part_faces], append=True)
    terrain = mesh.submesh([np.flatnonzero(np.all(colours == PART_COLORS["terrain"], axis=1))],
                           append=True)

    assert part.is_watertight
    # Flush with the ground it replaces, and as thick as asked.
    assert part.bounds[1][2] <= plain.bounds[1][2] + 1e-6
    thickness = part.volume / (part.area_faces[part.face_normals[:, 2] > 0.5].sum())
    assert thickness == pytest.approx(0.3, rel=0.05)
    # Terrain and inset together hold the plain terrain's volume.
    assert terrain.volume + part.volume == pytest.approx(plain.volume, rel=1e-3)
