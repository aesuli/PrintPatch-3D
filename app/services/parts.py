"""Mesh part classes and colours, and feature accessors shared by the mesh modules."""
from __future__ import annotations

import contextlib

import numpy as np
import trimesh

from .scene import SceneFeature


def _feature_tags(feature: SceneFeature | dict) -> dict:
    if isinstance(feature, SceneFeature):
        return feature.tags
    return feature.get("properties", {}).get("tags", {}) or {}


def _feature_geometry(feature: SceneFeature | dict) -> dict:
    if isinstance(feature, SceneFeature):
        return feature.geometry
    return feature.get("geometry") or {}


PART_COLORS = {
    "terrain": [112, 154, 86, 255],
    "road": [120, 120, 120, 255],
    "sidewalk": [174, 174, 174, 255],
    "bridge": [92, 92, 92, 255],
    "railway": [87, 74, 66, 255],
    "water": [55, 145, 205, 255],
    "building": [204, 143, 76, 255],
    "wall": [158, 152, 140, 255],
    "structure": [80, 126, 117, 255],
    "frame": [210, 205, 190, 255],
    "label": [47, 47, 47, 255],
}


# Land-cover materials are the profile's own, so their parts take reserved
# slots: the n-th material of ``landcover.materials`` is ``landcover_nn``.
# These colours only identify the part; export shows the material's colour.
LANDCOVER_PARTS = tuple(f"landcover_{index:02d}" for index in range(1, 17))
for _index, _name in enumerate(LANDCOVER_PARTS):
    PART_COLORS[_name] = [72 + _index * 8, 104 + _index * 5, 41, 255]
assert len({tuple(color) for color in PART_COLORS.values()}) == len(PART_COLORS)


# Earlier protected classes own volume where different classes overlap.
_PRIORITY_SOLID_CLASSES = ("building", "wall", "structure", "bridge")


_SURFACE_SOLID_CLASSES = {"terrain", "road", "sidewalk", "railway", "water", *LANDCOVER_PARTS}


def split_mesh(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """``mesh.split(only_watertight=False)``, in time linear in the mesh.

    trimesh builds each part from the parent's cached normals and colours,
    and every read checks those caches by hashing all of the parent's
    vertices and faces: parts × size, 7 of the 28 minutes of a 3 km city
    patch. Nothing changes the mesh while it is split, so its caches are
    checked once and then locked.
    """
    mesh.face_normals, mesh.face_adjacency  # fill the caches before locking
    visual_cache = getattr(mesh.visual, "_cache", None)
    with mesh._cache, (visual_cache if visual_cache is not None else contextlib.nullcontext()):
        return mesh.split(only_watertight=False)


def count_components(mesh: trimesh.Trimesh) -> int:
    """``len(mesh.split(only_watertight=False))`` without building the parts."""
    return len(trimesh.graph.connected_components(
        edges=mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1))
