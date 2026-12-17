"""Print finishing: shapes, edges, frame and labels, hollow base, tiles."""
import io
import math
import zipfile

import numpy as np
import pytest
import trimesh

from app.render_profiles import RenderProfile
from app.services import strokefont
from app.services.finishing import finish, needs_finishing, split_parts
from app.services.parts import split_mesh
from app.services.solids import unpinch
from tests.helpers import API_PATCH, paint


def model(width=120.0, height=80.0, base=6.0, dense=False):
    """A terrain block (floor at -base, top at 0) with a building on it.

    ``dense`` subdivides the terrain like a real DEM surface.
    """
    terrain = trimesh.creation.box(extents=[width, height, base])
    terrain.apply_translation([0, 0, -base / 2])
    if dense:
        terrain = terrain.subdivide_to_size(8.0)
    building = trimesh.creation.box(extents=[10, 10, 12])
    building.apply_translation([20, 5, 6])
    return trimesh.util.concatenate([paint(terrain, "terrain"), paint(building, "building")])


CTX = {"title": "Pisa", "lat": 43.72, "lon": 10.40, "rotation_deg": 30.0, "mm_per_m": 0.2, "denominator": 5000}


def run(profile, shape="rectangle", mesh=None, width=120.0, height=80.0):
    return finish(mesh or model(width, height), profile=profile, shape=shape,
                  width_mm=width, height_mm=height, ctx=CTX)


def test_default_profile_leaves_the_model_untouched():
    mesh = model()
    done = finish(mesh, profile=RenderProfile(), shape="rectangle", width_mm=120, height_mm=80, ctx=CTX)
    assert done.assembled is mesh and done.tiles == [("model", mesh)]
    assert not needs_finishing(RenderProfile(), "rectangle")


def test_split_parts_groups_faces_by_colour():
    parts = split_parts(model())
    assert set(parts) == {"terrain", "building"}
    assert all(p.is_watertight for p in parts.values())


@pytest.mark.parametrize("shape,radius", [("circle", 40.0), ("hexagon", 80 / math.sqrt(3))])
def test_round_shapes_are_cut_from_the_box(shape, radius):
    done = run(RenderProfile(), shape=shape)
    xy = done.assembled.vertices[:, :2]
    assert np.max(np.hypot(xy[:, 0], xy[:, 1])) <= radius + 1e-3
    assert np.max(np.hypot(xy[:, 0], xy[:, 1])) >= radius * 0.95
    assert done.assembled.is_watertight or len(done.assembled.split()) >= 2
    assert "shape" in done.report


def test_bottom_chamfer_shrinks_only_the_underside():
    done = run(RenderProfile(base={"edge": "bottom_chamfer", "chamfer_mm": 1.0}))
    terrain = split_parts(done.assembled)["terrain"]
    bottom = terrain.vertices[np.isclose(terrain.vertices[:, 2], -6.0)]
    top = terrain.vertices[np.isclose(terrain.vertices[:, 2], 0.0)]
    assert np.max(np.abs(bottom[:, 0])) == pytest.approx(59.0, abs=1e-3)
    assert np.max(np.abs(top[:, 0])) == pytest.approx(60.0, abs=1e-3)


def test_frame_and_labels_add_coloured_parts_on_the_base():
    profile = RenderProfile(labels={"frame_width_mm": 5, "title": True, "coordinates": True,
                                    "scale_bar": True, "north_arrow": True})
    done = run(profile)
    parts = split_parts(done.assembled)
    assert {"frame", "label"} <= set(parts)
    frame_top = parts["frame"].bounds[1][2]
    assert frame_top == pytest.approx(-6.0 + profile.base.thickness_mm, abs=1e-3)
    assert parts["label"].bounds[0][2] >= frame_top - 0.01
    assert parts["label"].bounds[1][2] == pytest.approx(frame_top + 0.6, abs=0.01)
    # The label band sits south of the model.
    assert parts["label"].bounds[1][1] < -40.0
    assert done.report["labels"]["lines"] == 2



@pytest.mark.parametrize("shape", ["circle", "hexagon"])
def test_round_frames_are_an_offset_of_the_shape_with_labels_along_it(shape):
    from shapely.geometry import MultiPoint

    from app.services.finishing import _footprint, outline_polygon

    profile = RenderProfile(labels={"frame_width_mm": 3, "title": True, "coordinates": True,
                                    "scale_bar": True, "north_arrow": True})
    done = run(profile, shape=shape)
    parts = split_parts(done.assembled)
    band = done.report["labels"]["band_mm"]
    assert done.report["labels"]["layout"] == "ring"
    outline = outline_polygon(shape, 120.0, 80.0)
    offset = outline.buffer(3 + band, join_style="mitre")
    frame = _footprint(parts["frame"])
    # The frame is the outline grown evenly all round, not a plinth.
    assert frame.symmetric_difference(offset.difference(outline)).area < 0.01 * frame.area
    labels = parts["label"]
    xy = MultiPoint(labels.vertices[:, :2].tolist())
    assert offset.buffer(1e-3).contains(xy) and not outline.intersects(xy)
    # Title at the bottom, coordinates at the top, marks on the lower sides.
    pieces = [_footprint(piece).centroid for piece in split_mesh(labels)]
    assert any(p.y < -40 and abs(p.x) < 15 for p in pieces)
    assert any(p.y > 40 and abs(p.x) < 15 for p in pieces)
    assert any(p.x < -30 and p.y < 0 for p in pieces) and any(p.x > 30 and p.y < 0 for p in pieces)


def _scale_label(bar, ratio):
    profile = RenderProfile(labels={"frame_width_mm": 5, "scale_bar": bar, "scale_ratio": ratio})
    return split_parts(run(profile).assembled).get("label")


def test_scale_bar_and_ratio_switch_independently():
    assert _scale_label(False, False) is None
    spans = {}
    for combo in [(True, False), (False, True), (True, True)]:
        (x0, _y0, _z0), (x1, _y1, _z1) = _scale_label(*combo).bounds
        # Each sits at the right end of the band, a margin in from its edge.
        assert 50.0 < x1 < 65.0
        spans[combo] = x1 - x0
    # The ratio is short text; next to it the bar adds its length.
    assert spans[(False, True)] < 25.0
    assert spans[(True, True)] > spans[(False, True)] + 10.0

def test_hollow_base_removes_material_under_thick_terrain():
    thick = model(base=20.0)
    profile = RenderProfile(base={"hollow": True, "hollow_wall_mm": 2.0})
    done = run(profile, mesh=thick)
    terrain = split_parts(done.assembled)["terrain"]
    assert terrain.volume < split_parts(thick)["terrain"].volume * 0.5
    assert done.report["hollow"]["applied"] is True


def test_vent_channels_open_the_cavity_through_each_side():
    thick = model(base=20.0, dense=True)
    plain = run(RenderProfile(base={"hollow": True, "hollow_wall_mm": 2.0}), mesh=thick.copy())
    vented = run(RenderProfile(base={"hollow": True, "hollow_wall_mm": 2.0, "vents": True,
                                     "vent_size_mm": 3.0}), mesh=thick.copy())
    assert vented.report["hollow"]["vents"] == 4
    assert "vents" not in plain.report["hollow"]
    terrain = split_parts(vented.assembled)["terrain"]
    assert terrain.volume < split_parts(plain.assembled)["terrain"].volume
    # Floor-level points in the middle of each shell side are open; the shell
    # beside the channel is not.
    floor = -20.0 + 1.0
    def solid_at(x, y):
        probe = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
        probe.apply_translation([x, y, floor])
        hit = trimesh.boolean.intersection([terrain, probe], engine="manifold")
        return not hit.is_empty and hit.volume > 0.1
    assert not any(solid_at(*p) for p in [(59, 0), (-59, 0), (0, 39), (0, -39)])
    assert solid_at(59, 10) and solid_at(10, 39)


def test_vent_channels_skip_sides_with_thin_terrain_over_the_shell():
    # A 5 mm base keeps a cavity (wall 1) but too little terrain over a 4 mm vent.
    done = run(RenderProfile(base={"hollow": True, "hollow_wall_mm": 1.0, "vents": True,
                                   "vent_size_mm": 4.0}), mesh=model(base=4.5, dense=True))
    assert done.report["hollow"]["applied"] and done.report["hollow"]["vents"] == 0


@pytest.mark.parametrize("join", ["butt", "pins", "dovetails"])
def test_tiles_fit_the_bed_and_keep_the_volume(join):
    profile = RenderProfile(printer={"bed_width_mm": 70, "bed_depth_mm": 70},
                            base={"thickness_mm": 6.0},
                            tiling={"join": join, "margin_mm": 0})
    original = model()
    done = run(profile, mesh=original)
    assert len(done.tiles) == 4  # 120 × 80 mm on a 70 mm bed → 2 × 2
    assert sorted(name for name, _m in done.tiles) == ["A1", "A2", "B1", "B2"]
    for _name, tile in done.tiles:
        size = tile.bounds[1] - tile.bounds[0]
        limit = 70 + (profile.tiling.dovetail_mm if join == "dovetails" else 0) + 1e-3
        assert size[0] <= limit and size[1] <= limit
    total = sum(tile.volume for _n, tile in done.tiles)
    if join == "pins":
        assert done.extras["pins"].volume > 0
        assert total < original.volume
    else:
        # Tabs move material between neighbours; slot clearance removes a little.
        assert total == pytest.approx(original.volume, rel=0.01)
    assert "README" not in done.readme and "A1" in done.readme


def _cells_solid(cells, size, x0, y0, height):
    """A watertight-looking slab over grid cells, vertices shared between cells."""
    index, vertices, faces = {}, [], []

    def vertex(i, j, k):
        if (i, j, k) not in index:
            index[(i, j, k)] = len(vertices)
            vertices.append((x0 + i * size, y0 + j * size, k * height))
        return index[(i, j, k)]

    def quad(a, b, c, d):
        faces.extend([(a, b, c), (a, c, d)])

    for i, j in cells:
        quad(vertex(i, j, 1), vertex(i + 1, j, 1), vertex(i + 1, j + 1, 1), vertex(i, j + 1, 1))
        quad(vertex(i, j, 0), vertex(i, j + 1, 0), vertex(i + 1, j + 1, 0), vertex(i + 1, j, 0))
        for (di, dj), (a, b) in {(0, -1): ((i, j), (i + 1, j)), (1, 0): ((i + 1, j), (i + 1, j + 1)),
                                 (0, 1): ((i + 1, j + 1), (i, j + 1)), (-1, 0): ((i, j + 1), (i, j))}.items():
            if (i + di, j + dj) not in cells:
                quad(vertex(*a, 0), vertex(*b, 0), vertex(*b, 1), vertex(*a, 1))
    return trimesh.Trimesh(vertices, faces, process=False)


def test_unpinch_makes_a_volume_without_moving_geometry():
    road = _cells_solid({(0, 0), (1, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)}, 5.0, 0.0, 0.0, 1.0)
    fixed, split = unpinch(road)
    assert split == 1 and fixed.is_volume
    assert fixed.volume == pytest.approx(175.0)
    assert len(fixed.vertices) == len(road.vertices) + 2  # both ends of the edge
    assert np.array_equal(np.unique(fixed.vertices, axis=0), np.unique(road.vertices, axis=0))
    clean = _cells_solid({(0, 0), (1, 0)}, 5.0, 0.0, 0.0, 1.0)
    assert unpinch(clean) == (clean, 0)


def test_unpinch_ignores_a_zero_area_face_on_the_pinched_edge():
    road = _cells_solid({(0, 0), (1, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)}, 5.0, 0.0, 0.0, 1.0)
    edges = road.edges_sorted
    groups = trimesh.grouping.group_rows(edges, require_count=None)
    a, b = next(edges[group[0]] for group in groups if len(group) == 4)
    # Seen on dense terrain: a sliver face with a repeated vertex.
    sliver = trimesh.Trimesh(road.vertices, np.vstack([road.faces, [[a, b, a]]]), process=False)
    fixed, split = unpinch(sliver)
    assert split == 1
    assert np.array_equal(np.unique(fixed.vertices, axis=0), np.unique(road.vertices, axis=0))


def test_tiles_keep_a_part_that_touches_itself():
    # A ring of road cells whose last cell meets the first only at a corner:
    # one connected solid using one vertical edge four times, like a road
    # network meeting itself at a point.  The Boolean backend rejects such a
    # mesh; the tiles must still keep the road.
    cells = {(0, 0), (1, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)}
    road = _cells_solid(cells, 5.0, -7.5, 0.0, 1.0)
    assert not road.is_watertight and len(road.split(only_watertight=False)) == 1
    mesh = trimesh.util.concatenate([model(), paint(road, "road")])
    profile = RenderProfile(printer={"bed_width_mm": 70, "bed_depth_mm": 90},
                            tiling={"join": "butt", "margin_mm": 0})
    done = run(profile, mesh=mesh)
    assert len(done.tiles) == 2  # the seam runs at x = 0, across the road
    roads = [split_parts(tile).get("road") for _n, tile in done.tiles]
    assert sum(part.volume for part in roads if part is not None) == pytest.approx(175.0, rel=1e-6)
    assert "dropped_bodies" not in done.report
    # The one shared edge is split once for each tile it is clipped to.
    assert done.report["unpinched_edges"] == 2


def _seam_model():
    # On a 70 mm bed the 120 mm model splits at x = 0.  The wall reaches
    # 2 mm past the seam (within the 5 mm margin); the road 8 mm both ways.
    wall = trimesh.creation.box(bounds=[[-8, 10, 0], [2, 14, 2]])
    road = trimesh.creation.box(bounds=[[-8, -20, 0], [8, -16, 1]])
    return trimesh.util.concatenate([model(), paint(wall, "wall"), paint(road, "road")])


def _part_volumes(done, name):
    return {tile_name: (split_parts(tile)[name].volume if name in split_parts(tile) else 0.0)
            for tile_name, tile in done.tiles}


@pytest.mark.parametrize("gap", [False, True])
def test_seams_bend_around_objects_within_the_margin(gap):
    profile = RenderProfile(printer={"bed_width_mm": 70, "bed_depth_mm": 90},
                            output={"assembly_gap_enabled": gap},
                            tiling={"join": "butt", "margin_mm": 0})
    done = run(profile, mesh=_seam_model())
    assert _part_volumes(done, "wall") == {"A1": pytest.approx(80.0), "B1": 0.0}
    road = _part_volumes(done, "road")
    assert road["A1"] == pytest.approx(32.0) and road["B1"] == pytest.approx(32.0)
    assert done.report["tiles"]["seams"] == {"seam_margin_mm": 5.0, "kept_whole": 1, "cut_straight": 1, "rejected": 0}
    tiles = dict(done.tiles)
    # Tile A reaches past the seam only where the wall is, by the gap too.
    grow = profile.output.assembly_horizontal_gap_mm if gap else 0.0
    assert tiles["A1"].bounds[1][0] == pytest.approx(2.0 + grow)
    terrain = split_parts(tiles["B1"])["terrain"]
    assert terrain.bounds[0][0] == pytest.approx(0.0)
    assert sum(t.volume for t in tiles.values()) == pytest.approx(_seam_model().volume, rel=1e-6)


def test_seam_margin_zero_cuts_straight():
    profile = RenderProfile(printer={"bed_width_mm": 70, "bed_depth_mm": 90},
                            tiling={"join": "butt", "margin_mm": 0, "seam_margin_mm": 0})
    done = run(profile, mesh=_seam_model())
    assert _part_volumes(done, "wall") == {"A1": pytest.approx(64.0), "B1": pytest.approx(16.0)}
    assert done.report["tiles"]["seams"]["kept_whole"] == 0


def test_seam_margin_leaves_room_on_the_bed():
    # 120 mm on a 62 mm bed: two tiles would fit straight, but not with
    # 5 mm of bend past the seam, so the model splits into three.
    bed = {"bed_width_mm": 62, "bed_depth_mm": 90}
    straight = run(RenderProfile(printer=bed, tiling={"join": "butt", "margin_mm": 0, "seam_margin_mm": 0}))
    bent = run(RenderProfile(printer=bed, tiling={"join": "butt", "margin_mm": 0}))
    assert len(straight.tiles) == 2 and len(bent.tiles) == 3


def test_tiling_falls_back_to_flat_joints_on_a_thin_base():
    profile = RenderProfile(printer={"bed_width_mm": 70, "bed_depth_mm": 70},
                            tiling={"join": "pins", "margin_mm": 0})
    done = run(profile, mesh=model(base=2.0))
    assert done.report["tiles"]["applied_join"] == "butt"
    assert "fallback" in done.report["tiles"]


def test_stroke_font_renders_known_glyphs():
    shape = strokefont.render("Città 1:5000", 5.0, 0.8)
    assert shape.area > 0
    assert strokefont.text_width("AB", 6.0) == pytest.approx(10.0)
    assert strokefont.text_width("Città", 6.0) == strokefont.text_width("Citta", 6.0)
    assert strokefont.render("Città", 6.0, 0.8).area > strokefont.render("Citta", 6.0, 0.8).area
    assert strokefont.normalise("Straße") == "Strasse"
    assert all(c in strokefont.GLYPHS for c in "()-.,/:;?!\"=+*<>[]")
    assert all(c in strokefont.GLYPHS for c in "abcdefghijklmnopqrstuvwxyz")


def test_tiled_export_downloads_a_zip_with_readme(client):
    response = client.post("/export", json={
        **API_PATCH, "format": "stl", "mm_per_m": 4,
        "profile": {"layers": {"buildings": False, "roads": False},
                    "printer": {"bed_width_mm": 40, "bed_depth_mm": 40},
                    "tiling": {"join": "butt", "margin_mm": 0}},
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["filename"].endswith(".zip")
    assert body["stats"]["tile_count"] > 1
    data = client.get(body["download_url"]).content
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "README.txt" in names and any(n.startswith("tile_A1") for n in names)


def test_circle_patch_and_labels_through_the_api(client):
    response = client.post("/export", json={
        "patch": {**API_PATCH["patch"], "shape": "circle"}, "format": "3mf", "mm_per_m": 4, "title": "Test",
        "profile": {"labels": {"frame_width_mm": 3, "title": True}},
    })
    assert response.status_code == 200, response.text
    stats = response.json()["stats"]
    assert stats["finishing"]["shape"]["shape"] == "circle"
    assert stats["finishing"]["labels"]["lines"] == 1


def test_pin_and_dovetail_clearances_are_separate_settings():
    base = {"printer": {"bed_width_mm": 70, "bed_depth_mm": 70}, "base": {"thickness_mm": 6.0}}

    def tiled_volume(join, **tiling):
        profile = RenderProfile(**base, tiling={"join": join, "margin_mm": 0, **tiling})
        return sum(t.volume for _n, t in run(profile).tiles)

    # Wider clearance removes more material around holes and slots.
    assert tiled_volume("pins", pin_clearance_mm=0.6) < tiled_volume("pins", pin_clearance_mm=0.1)
    assert tiled_volume("dovetails", dovetail_clearance_mm=0.6) < tiled_volume("dovetails", dovetail_clearance_mm=0.1)
    # Each joint ignores the other's clearance.
    assert tiled_volume("pins", dovetail_clearance_mm=0.6) == pytest.approx(tiled_volume("pins"))


def test_a_triangle_is_its_own_counter_clockwise_triangulation():
    from shapely.geometry import Polygon
    from app.services.solids import _surface_triangles
    clockwise = Polygon([(0, 0), (0, 1), (1, 0)])
    [triangle] = list(_surface_triangles(clockwise))
    assert triangle.equals(clockwise)
    assert triangle.exterior.is_ccw
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert sum(t.area for t in _surface_triangles(square)) == pytest.approx(1.0)


def test_print_tolerance_is_a_tenth_of_a_millimetre_on_the_print():
    from app.render_profiles import RenderProfile
    from app.services.features import _print_tolerance_m
    assert _print_tolerance_m(RenderProfile().mesh_settings(0.02)) == pytest.approx(5.0)  # 1:50 000
    assert _print_tolerance_m(RenderProfile().mesh_settings(0.2)) == pytest.approx(0.5)   # 1:5 000
    assert _print_tolerance_m({}) == 0.0


def test_flat_water_takes_the_median_inside_or_of_the_twelve_nearest():
    from shapely.geometry import box
    from app.services.water import _flat_water_components
    dem = [{"lon": x * 0.001, "lat": y * 0.001, "elev": float(x + 10 * y)}
           for x in range(10) for y in range(10)]
    inside, = _flat_water_components(box(0.0025, 0.0025, 0.0035, 0.0045), dem)
    assert inside[1] == pytest.approx(38.0)  # samples (3, 3) and (3, 4): 33 and 43
    far, = _flat_water_components(box(0.02, 0.02, 0.021, 0.021), dem)
    nearest = sorted(dem, key=lambda p: (0.02 - p["lon"]) ** 2 + (0.02 - p["lat"]) ** 2)[:12]
    import statistics
    assert far[1] == pytest.approx(statistics.median(p["elev"] for p in nearest), abs=6)
