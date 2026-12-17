"""Model file export: STL, coloured 3MF and OBJ."""
from __future__ import annotations

import uuid
from pathlib import Path

import trimesh

from .parts import LANDCOVER_PARTS, PART_COLORS, split_mesh


def export_to_file(
    mesh: trimesh.Trimesh,
    *,
    fmt: str,
    out_dir: Path,
    job_id: str | None = None,
    part_colors: dict[str, str] | None = None,
    part_extruders: dict[str, int] | None = None,
    part_names: dict[str, str] | None = None,
) -> tuple[Path, int]:
    """Write ``mesh`` as STL, OBJ or 3MF.

    ``part_names`` names parts in the file (land-cover slots take their
    material's name); land-cover slots it does not name are unused.
    """
    job_id = job_id or uuid.uuid4().hex[:12]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{job_id}.{fmt}"
    if fmt not in ("stl", "obj", "3mf"):
        raise ValueError(f"unsupported format: {fmt}")
    if fmt == "3mf":
        _export_colored_3mf(mesh, path, part_colors, part_extruders, part_names)
    elif fmt == "obj":
        _export_colored_obj(mesh, path, part_colors, part_names)
    else:
        # STL has no portable color standard; use OBJ or 3MF for materials.
        mesh.export(path)
    return path, path.stat().st_size


def _hex_rgba(value: str) -> list[int]:
    value = value.lstrip("#")
    return [int(value[i:i + 2], 16) for i in (0, 2, 4)] + [255]


def _exported_parts(part_names: dict[str, str] | None) -> list[str]:
    """Parts a file declares: every fixed part, and the land-cover slots in use."""
    names = part_names or {}
    return [name for name in PART_COLORS
            if name not in LANDCOVER_PARTS or name in names]


# Written as text: OrcaSlicer matches these element names literally, so an
# ``ns0:`` prefix (ElementTree's default) makes it find no model in the file.
_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\
</Types>
"""
_RELATIONSHIPS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\
<Relationship Target="/3D/3dmodel.model" Id="rel0" \
Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\
</Relationships>
"""


def _export_colored_3mf(mesh: trimesh.Trimesh, path: Path,
                        part_colors: dict[str, str] | None = None,
                        part_extruders: dict[str, int] | None = None,
                        part_names: dict[str, str] | None = None) -> None:
    """Write one 3MF object per adjacent, colored solid.

    ``part_colors`` overrides the display colour per part; ``part_extruders``
    assigns filament slots through OrcaSlicer/Bambu Studio's
    ``Metadata/model_settings.config`` (0 leaves the slicer default).
    """
    from xml.etree import ElementTree as ET
    import zipfile

    import numpy as np

    core_ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", core_ns)

    def element(parent, name, attributes=None):
        return ET.SubElement(parent, f"{{{core_ns}}}{name}", attributes or {})

    model = ET.Element(f"{{{core_ns}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    metadata = element(model, "metadata", {"name": "Title"})
    metadata.text = "PrintPatch 3D multi-part model"
    resources = element(model, "resources")
    materials = element(resources, "basematerials", {"id": "1"})
    material_index: dict[tuple[int, int, int, int], int] = {}
    declared = _exported_parts(part_names)
    for index, name in enumerate(declared):
        rgba = PART_COLORS[name]
        material_index[tuple(rgba)] = index
        shown = _hex_rgba(part_colors[name]) if part_colors and name in part_colors else rgba
        element(materials, "base", {
            "name": (part_names or {}).get(name, name),
            "displaycolor": "#" + "".join(f"{channel:02X}" for channel in shown),
        })

    colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
    if len(colors) != len(mesh.faces):
        colors = np.tile(
            np.asarray(PART_COLORS["terrain"], dtype=np.uint8),
            (len(mesh.faces), 1),
        )
    if not len(mesh.faces):
        raise ValueError("cannot export an empty mesh to 3MF")
    # The manifold Boolean backend owns topology, not semantic face colours.
    # Its output normally has trimesh's neutral default colour, which is not a
    # member of PART_COLORS.  Keep every such face by assigning it the neutral
    # terrain material; otherwise the coloured-part loop below would silently
    # select no triangles and falsely report an empty 3MF.
    known_color = np.zeros(len(colors), dtype=bool)
    for name in declared:
        known_color |= np.all(colors == np.asarray(PART_COLORS[name], dtype=np.uint8), axis=1)
    if not np.all(known_color):
        colors = colors.copy()
        colors[~known_color] = np.asarray(PART_COLORS["terrain"], dtype=np.uint8)
    object_ids: list[str] = []
    object_parts: dict[str, str] = {}
    next_object_id = 2
    for part_name in declared:
        rgba = PART_COLORS[part_name]
        selected = np.flatnonzero(np.all(colors == np.asarray(rgba), axis=1))
        if not len(selected):
            continue
        colored_mesh = mesh.submesh([selected], append=True, repair=False)
        components = split_mesh(colored_mesh)
        shown_name = (part_names or {}).get(part_name, part_name)
        for number, component in enumerate(components, start=1):
            object_id = str(next_object_id)
            next_object_id += 1
            object_ids.append(object_id)
            object_parts[object_id] = part_name
            name = shown_name if len(components) == 1 else f"{shown_name}_{number:03d}"
            object_element = element(resources, "object", {
                "id": object_id,
                "type": "model",
                "name": name,
                "pid": "1",
                "pindex": str(material_index[tuple(rgba)]),
            })
            mesh_element = element(object_element, "mesh")
            vertices_element = element(mesh_element, "vertices")
            for x, y, z in component.vertices:
                element(vertices_element, "vertex", {
                    "x": f"{x:.9g}", "y": f"{y:.9g}", "z": f"{z:.9g}",
                })
            triangles_element = element(mesh_element, "triangles")
            for first, second, third in component.faces:
                element(triangles_element, "triangle", {
                    "v1": str(first), "v2": str(second), "v3": str(third),
                })
    if not object_ids:
        raise ValueError("cannot export an empty mesh to 3MF")
    assembly_id = str(next_object_id)
    assembly = element(resources, "object", {
        "id": assembly_id,
        "type": "model",
        "name": "PrintPatch 3D",
    })
    component_list = element(assembly, "components")
    for object_id in object_ids:
        element(component_list, "component", {"objectid": object_id})
    build = element(model, "build")
    element(build, "item", {"objectid": assembly_id})
    model_bytes = ET.tostring(model, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", _CONTENT_TYPES)
        package.writestr("_rels/.rels", _RELATIONSHIPS)
        package.writestr("3D/3dmodel.model", model_bytes)
        if part_extruders and any(part_extruders.get(p, 0) for p in object_parts.values()):
            config = ET.Element("config")
            obj = ET.SubElement(config, "object", {"id": assembly_id})
            ET.SubElement(obj, "metadata", {"key": "name", "value": "PrintPatch 3D"})
            for object_id, part_name in object_parts.items():
                part = ET.SubElement(obj, "part", {"id": object_id, "subtype": "normal_part"})
                ET.SubElement(part, "metadata", {
                    "key": "name", "value": (part_names or {}).get(part_name, part_name)})
                slot = part_extruders.get(part_name, 0)
                if slot:
                    ET.SubElement(part, "metadata", {"key": "extruder", "value": str(slot)})
            package.writestr("Metadata/model_settings.config",
                             ET.tostring(config, encoding="utf-8", xml_declaration=True))


def _export_colored_obj(mesh: trimesh.Trimesh, path: Path,
                        part_colors: dict[str, str] | None = None,
                        part_names: dict[str, str] | None = None) -> None:
    """Write an OBJ with named materials and the common vertex-RGB extension.

    Vertices are emitted per face because a vertex on a material boundary can
    legitimately have two colours.  This makes colours visible even in OBJ
    readers that support vertex RGB but do not automatically fetch the MTL.
    """
    import numpy as np

    path = Path(path)
    material_path = path.with_suffix(".mtl")
    import re

    known = {
        tuple(value): re.sub(r"\s+", "_", (part_names or {}).get(name, name))
        for name, value in PART_COLORS.items()
    }
    shown = {
        tuple(value): tuple(_hex_rgba(part_colors[name]))
        for name, value in PART_COLORS.items()
        if part_colors and name in part_colors
    }
    colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
    if len(colors) != len(mesh.faces):
        colors = np.tile(np.asarray(PART_COLORS["terrain"], dtype=np.uint8), (len(mesh.faces), 1))

    material_names: dict[tuple[int, int, int, int], str] = {}
    for color in colors:
        rgba = tuple(int(channel) for channel in color)
        material_names.setdefault(
            rgba, known.get(rgba, "color_" + "".join(f"{channel:02x}" for channel in rgba[:3]))
        )

    mtl_lines = ["# PrintPatch 3D materials"]
    for rgba, name in material_names.items():
        red, green, blue, alpha = shown.get(rgba, rgba)
        mtl_lines.extend([
            f"newmtl {name}",
            f"Kd {red / 255.0:.6f} {green / 255.0:.6f} {blue / 255.0:.6f}",
            f"d {alpha / 255.0:.6f}",
            "illum 1",
            "",
        ])
    material_path.write_text("\n".join(mtl_lines), encoding="utf-8")

    obj_lines = [
        "# PrintPatch 3D coloured mesh",
        f"mtllib {material_path.name}",
    ]
    vertex_index = 1
    current_material = None
    for face, color in zip(mesh.faces, colors):
        rgba = tuple(int(channel) for channel in color)
        material = material_names[rgba]
        if material != current_material:
            obj_lines.extend([f"o {material}", f"usemtl {material}"])
            current_material = material
        rgb = [channel / 255.0 for channel in shown.get(rgba, rgba)[:3]]
        for index in face:
            x, y, z = mesh.vertices[index]
            obj_lines.append(
                f"v {x:.9g} {y:.9g} {z:.9g} "
                f"{rgb[0]:.6f} {rgb[1]:.6f} {rgb[2]:.6f}"
            )
        obj_lines.append(f"f {vertex_index} {vertex_index + 1} {vertex_index + 2}")
        vertex_index += 3
    path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
