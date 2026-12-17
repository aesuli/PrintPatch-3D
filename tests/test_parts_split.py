import numpy as np
import trimesh

from app.services.parts import count_components, split_mesh


def _bodies():
    boxes = []
    for i, colour in enumerate(([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255])):
        box = trimesh.creation.box(extents=(1, 1, 1))
        box.apply_translation((3 * i, 0, 0))
        box.visual.face_colors = colour
        boxes.append(box)
    # A lone triangle is a part too.
    boxes.append(trimesh.Trimesh(vertices=[[20, 0, 0], [21, 0, 0], [20, 1, 0]], faces=[[0, 1, 2]]))
    return trimesh.util.concatenate(boxes)


def test_split_mesh_matches_trimesh_split():
    mesh = _bodies()
    expected = mesh.split(only_watertight=False)
    parts = split_mesh(mesh)
    assert len(parts) == len(expected) == 4
    for got, want in zip(parts, expected):
        assert np.array_equal(got.vertices, want.vertices)
        assert np.array_equal(got.faces, want.faces)
        assert np.array_equal(got.visual.face_colors, want.visual.face_colors)


def test_split_mesh_leaves_the_mesh_usable_after_a_change():
    mesh = _bodies()
    split_mesh(mesh)
    mesh.apply_translation((1, 0, 0))  # the cache lock is released
    assert mesh.bounds[0][0] == 0.5


def test_count_components_counts_the_parts_split_would_make():
    mesh = _bodies()
    assert count_components(mesh) == len(mesh.split(only_watertight=False)) == 4
    assert count_components(trimesh.Trimesh()) == 0
