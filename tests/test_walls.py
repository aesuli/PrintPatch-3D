"""Walls and barriers."""
import pytest

from app.render_profiles import RenderProfile
from app.services.mesh import build_full_mesh
from tests.helpers import flat_patch, london_bbox, london_dem, make_scene


@pytest.mark.parametrize(
    ("barrier", "tags", "expected_height"),
    [
        ("wall", {"height": "2"}, 2.0),
        ("retaining_wall", {}, 1.5),
        ("city_wall", {}, 6.0),
    ],
)
def test_barrier_follows_terrain_as_a_thin_wall(
    barrier, tags, expected_height,
):
    feature = {
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1276, 51.5008], [-0.1274, 51.5008],
        ]},
        "properties": {
            "semantic_family": "structure",
            "tags": {"barrier": barrier, **tags},
        },
    }
    mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature), include_buildings=False,
    )
    wall_faces = [
        index for index, color in enumerate(mesh.visual.face_colors)
        if tuple(color) == (158, 152, 140, 255)
    ]
    assert wall_faces
    wall = mesh.submesh([wall_faces], append=True, repair=False)
    elevations_by_xy = {}
    for x, y, z in wall.vertices:
        elevations_by_xy.setdefault(
            (round(float(x), 6), round(float(y), 6)), []
        ).append(float(z))
    local_heights = [
        max(values) - min(values) for values in elevations_by_xy.values()
    ]
    bottom_profile = [min(values) for values in elevations_by_xy.values()]

    assert all(
        height == pytest.approx(expected_height, abs=1e-6)
        for height in local_heights
    )
    assert max(bottom_profile) - min(bottom_profile) > 1.5
    assert wall.is_watertight
    assert stats["wall_meshes"] == 1
    assert stats["feature_decisions"]["rendered_walls"] == 1
    assert stats["feature_decisions"]["source_walls"] == 1
    assert "unsupported_family" not in stats["feature_decisions"]["omitted"]


def test_barrier_wall_omitted_when_walls_disabled():
    feature = {
        "geometry": {"type": "LineString", "coordinates": [
            [-0.1276, 51.5008], [-0.1274, 51.5008],
        ]},
        "properties": {
            "semantic_family": "structure",
            "tags": {"barrier": "city_wall"},
        },
    }
    _mesh, stats = build_full_mesh(
        london_bbox(), london_dem(), make_scene(feature),
        include_buildings=False, include_walls=False,
    )
    assert stats["wall_meshes"] == 0
    assert stats["feature_decisions"]["omitted"]["walls_disabled"] == 1


def test_symbolic_fence_respects_profile_and_minimum_printable_width():
    bbox, dem = flat_patch()
    fence = {"type": "Feature", "properties": {"tags": {"barrier": "fence"}}, "geometry": {"type": "LineString", "coordinates": [
        [10.002, 45.005], [10.008, 45.005],
    ]}}
    hidden, hidden_stats = build_full_mesh(bbox, dem, make_scene(fence), include_buildings=False)
    assert hidden_stats["wall_meshes"] == 0
    assert hidden_stats["feature_decisions"]["omitted"]["fence_policy_off"] == 1

    profile = RenderProfile(barriers={"fences": "symbolic"}, printer={"minimum_wall_mm": 0.8})
    mesh, stats = build_full_mesh(bbox, dem, make_scene(fence),
                                   include_buildings=False, scale=1.0,
                                   render_defaults=profile.mesh_settings())
    assert stats["wall_meshes"] == 1
    assert mesh.bounds[1][1] - mesh.bounds[0][1] >= 0.8
