"""Export formats: STL, OBJ and 3MF parts, colours and filament slots."""
import zipfile
from xml.etree import ElementTree as ET

import pytest
import trimesh

from app.services.mesh import build_full_mesh
from app.services.model_files import export_to_file
from app.services.parts import PART_COLORS
from app.services.solids import _drop_zero_volume_scraps
from app.services.scene import Scene
from tests.helpers import london_bbox, london_building, london_dem, paint


def test_export_stl_to_file(tmp_path):
    bbox = london_bbox()
    dem = london_dem()
    osm = {"type": "FeatureCollection", "features": [london_building()]}
    m, _ = build_full_mesh(bbox, dem, Scene.from_geojson(osm))
    path, size = export_to_file(m, fmt="stl", out_dir=tmp_path, job_id="tidy")
    assert path.exists()
    assert path.name == "tidy.stl"
    assert size > 0


def test_export_obj_to_file(tmp_path):
    bbox = london_bbox()
    dem = london_dem()
    osm = {"type": "FeatureCollection", "features": [london_building()]}
    m, _ = build_full_mesh(bbox, dem, Scene.from_geojson(osm))
    path, size = export_to_file(m, fmt="obj", out_dir=tmp_path, job_id="tidyobj")
    assert path.exists()
    assert path.suffix == ".obj"
    assert size > 0
    text = path.read_text(encoding="utf-8")
    assert "mtllib tidyobj.mtl" in text
    assert "usemtl terrain" in text
    assert path.with_suffix(".mtl").exists()


def test_export_3mf_has_named_parts_and_materials(tmp_path):
    features = {"features": [
        london_building(),
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50082], [-0.12741, 51.50082],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50082],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}
    mesh, _ = build_full_mesh(
        london_bbox(), london_dem(), Scene.from_geojson(features),
        surface_depth_mode="fixed", surface_depth_m=2.0,
    )
    path, size = export_to_file(
        mesh, fmt="3mf", out_dir=tmp_path, job_id="multipart"
    )

    assert size > 0
    assert path.name == "multipart.3mf"
    with zipfile.ZipFile(path) as package:
        assert set(package.namelist()) == {
            "[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"
        }
        root = ET.fromstring(package.read("3D/3dmodel.model"))
    namespace = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    materials = root.findall(".//m:basematerials/m:base", namespace)
    assert {material.attrib["name"] for material in materials} == {
        "terrain", "road", "bridge", "railway", "water", "building",
        "wall", "structure", "sidewalk", "frame", "label",
    }
    objects = root.findall(".//m:resources/m:object", namespace)
    part_objects = [
        item for item in objects
        if item.find("m:mesh", namespace) is not None
    ]
    assembly = next(
        item for item in objects
        if item.find("m:components", namespace) is not None
    )
    names = {item.attrib.get("name") for item in part_objects}
    assert any(name and name.startswith("terrain") for name in names)
    assert "road" in names
    assert "water" in names
    assert any(name and name.startswith("building") for name in names)
    material_indices = {
        material.attrib["name"]: str(index)
        for index, material in enumerate(materials)
    }
    components = assembly.findall("m:components/m:component", namespace)
    assert len(components) == len(part_objects)
    vertices_by_name = {}
    for item in part_objects:
        name = item.attrib["name"]
        part_name = next(
            category for category in PART_COLORS
            if name == category or name.startswith(f"{category}_")
        )
        assert item.attrib["pindex"] == material_indices[part_name]
        mesh_element = item.find("m:mesh", namespace)
        vertices = [
            [float(vertex.attrib[axis]) for axis in ("x", "y", "z")]
            for vertex in mesh_element.findall("m:vertices/m:vertex", namespace)
        ]
        faces = [
            [int(triangle.attrib[key]) for key in ("v1", "v2", "v3")]
            for triangle in mesh_element.findall(
                "m:triangles/m:triangle", namespace
            )
        ]
        solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        assert solid.is_watertight
        vertices_by_name[name] = {
            tuple(round(value, 5) for value in vertex) for vertex in vertices
        }
    terrain_vertices = set().union(*(
        vertices for name, vertices in vertices_by_name.items()
        if name.startswith("terrain")
    ))
    assert terrain_vertices & vertices_by_name["road"]
    assert len(root.findall("m:build/m:item", namespace)) == 1


def test_mesh_has_distinct_part_colors():
    features = {"features": [
        london_building(),
        {"geometry": {"type": "LineString", "coordinates": [
            [-0.12759, 51.5008], [-0.12741, 51.5008],
        ]}, "properties": {"tags": {"highway": "residential"}}},
        {"geometry": {"type": "Polygon", "coordinates": [[
            [-0.12759, 51.50082], [-0.12741, 51.50082],
            [-0.12741, 51.50088], [-0.12759, 51.50088],
            [-0.12759, 51.50082],
        ]]}, "properties": {"tags": {"natural": "water"}}},
    ]}
    mesh, _ = build_full_mesh(london_bbox(), london_dem(), Scene.from_geojson(features))

    colors = {tuple(color) for color in mesh.visual.face_colors}
    assert len(colors) == 4


def test_unsupported_format_rejected(tmp_path):
    bbox = london_bbox()
    dem = london_dem()
    osm = {"type": "FeatureCollection", "features": [london_building()]}
    m, _ = build_full_mesh(bbox, dem, Scene.from_geojson(osm))
    with pytest.raises(ValueError):
        export_to_file(m, fmt="ply", out_dir=tmp_path)


def _two_parts():
    terrain = paint(trimesh.creation.box(bounds=[[0, 0, 0], [20, 20, 4]]), "terrain")
    building = paint(trimesh.creation.box(bounds=[[5, 5, 4], [9, 9, 10]]), "building")
    return trimesh.util.concatenate([terrain, building])


def test_3mf_carries_part_colours_and_filament_slots(tmp_path):
    path, _size = export_to_file(_two_parts(), fmt="3mf", out_dir=tmp_path, job_id="m",
                                 part_colors={"terrain": "#112233"},
                                 part_extruders={"terrain": 1, "building": 2})
    with zipfile.ZipFile(path) as package:
        root = ET.fromstring(package.read("3D/3dmodel.model"))
        config = ET.fromstring(package.read("Metadata/model_settings.config"))
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    colours = {b.attrib["name"]: b.attrib["displaycolor"] for b in root.findall(".//m:base", ns)}
    assert colours["terrain"] == "#112233FF"
    slots = {part.find("metadata[@key='name']").attrib["value"]: part.find("metadata[@key='extruder']").attrib["value"]
             for part in config.iter("part")}
    assert slots == {"terrain": "1", "building": "2"}


def test_3mf_package_parts_use_unprefixed_element_names(tmp_path):
    # OrcaSlicer matches <Relationship> literally: a namespace prefix such as
    # ns0: makes it find no model and report the file as empty.
    path, _size = export_to_file(_two_parts(), fmt="3mf", out_dir=tmp_path, job_id="p")
    with zipfile.ZipFile(path) as package:
        for name in ("[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"):
            text = package.read(name).decode("utf-8")
            assert "<ns0:" not in text and "xmlns:" not in text, name
        rels = ET.fromstring(package.read("_rels/.rels"))
    ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    assert [r.attrib["Target"] for r in rels.iter(ns + "Relationship")] == ["/3D/3dmodel.model"]


def test_zero_volume_scraps_are_dropped_and_real_pieces_kept():
    box = trimesh.creation.box((1, 1, 1))
    tiny = trimesh.creation.box((0.05, 0.05, 0.05))
    tiny.apply_translation((3, 0, 0))
    # A flat four-face scrap: a tetrahedron squashed into a plane.
    scrap = trimesh.Trimesh([[5, 0, 0], [6, 0, 0], [5, 1, 0], [5.5, 0.5, 0]],
                            [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], process=False)
    part = trimesh.util.concatenate([box, tiny, scrap])

    kept, dropped = _drop_zero_volume_scraps([part])

    assert dropped == 1
    assert len(kept[0].split(only_watertight=False)) == 2
