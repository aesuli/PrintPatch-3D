"""Closed-solid helpers: validation, slivers, pinched edges, closing open surfaces."""
from __future__ import annotations

import logging
import math

import trimesh

from .geo import BBoxMetrics, lonlat_to_m, _origin
from .parts import PART_COLORS, split_mesh
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

logger = logging.getLogger(__name__)


class SingleSolidError(ValueError):
    """Raised when a requested one-piece printable model cannot be produced."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


def unpinch(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Separate sheets that share an edge, so the mesh is a volume again.

    An outline that touches itself at a corner (a road ring meeting at a
    point, an inset cut around a building) extrudes into solids sharing one
    vertical edge, used by four faces.  The shape is fine, but the manifold
    Boolean backend rejects it, so a clip or overlap subtraction would drop
    or skip the whole part.  Around each vertex of such an edge, the faces
    linked through ordinary two-face edges form one sheet each; every sheet
    after the first gets its own copy of the vertex.  Geometry is unchanged.
    Returns the mesh (a copy when changed) and the number of edges split.
    """
    import numpy as np

    if mesh.is_empty:
        return mesh, 0
    edges = mesh.edges_sorted
    groups = trimesh.grouping.group_rows(edges, require_count=None)
    use = {tuple(edges[group[0]]): len(group) for group in groups}
    bad = [key for key, count in use.items() if count > 2 and count % 2 == 0]
    if not bad:
        return mesh, 0
    faces = mesh.faces.copy()
    partners = _pinched_edge_partners(mesh, bad)
    vertices = [mesh.vertices]
    origin = list(range(len(mesh.vertices)))
    for vertex in sorted({v for key in bad for v in key}):
        around = np.flatnonzero((faces == vertex).any(axis=1))
        parent = {int(face): int(face) for face in around}

        def root(face):
            while parent[face] != face:
                parent[face] = parent[parent[face]]
                face = parent[face]
            return face

        by_edge: dict[tuple[int, int], list[int]] = {}
        for face in around:
            for other in faces[face]:
                if other != vertex:
                    a, b = sorted((origin[vertex], origin[int(other)]))
                    by_edge.setdefault((a, b), []).append(int(face))
        for key, linked in by_edge.items():
            if use.get(key) == 2 and len(linked) == 2:
                parent[root(linked[0])] = root(linked[1])
            for first, second in partners.get(key, ()):
                if first in parent and second in parent:
                    parent[root(first)] = root(second)
        sheets: dict[int, list[int]] = {}
        for face in around:
            sheets.setdefault(root(int(face)), []).append(int(face))
        for sheet in list(sheets.values())[1:]:
            copy = len(origin)
            origin.append(vertex)
            vertices.append(mesh.vertices[vertex][None, :])
            rows = np.asarray(sheet)
            faces[rows] = np.where(faces[rows] == vertex, copy, faces[rows])
    result = trimesh.Trimesh(np.vstack(vertices), faces, process=False)
    if len(mesh.visual.face_colors) == len(faces):
        result.visual.face_colors = mesh.visual.face_colors
    return result, len(bad)


def _pinched_edge_partners(mesh: trimesh.Trimesh, bad) -> dict:
    """Pair the faces around each over-used edge that bound the same solid.

    Seen down the edge, each face is a half-plane; the solid lies on the
    side away from its normal, so its partner is the next face that way.
    Pinched edges in a chain (two pieces sharing a whole wall top) are then
    still joined to their own walls.
    """
    import numpy as np

    edges = mesh.edges_sorted
    face_of_edge = mesh.edges_face
    wanted = set(bad)
    around: dict[tuple[int, int], list[int]] = {}
    for row, edge in enumerate(edges):
        key = (int(edge[0]), int(edge[1]))
        if key in wanted:
            around.setdefault(key, []).append(int(face_of_edge[row]))
    normals = mesh.face_normals
    pairs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (a, b), faces in around.items():
        axis = mesh.vertices[b] - mesh.vertices[a]
        axis = axis / (np.linalg.norm(axis) or 1.0)
        # A face on only the edge's two vertices has no area and no side.
        faces = [face for face in faces
                 if any(int(v) not in (a, b) for v in mesh.faces[face])]
        reference = None
        angles, turns = [], []
        for face in faces:
            third = next(int(v) for v in mesh.faces[face] if v not in (a, b))
            out = mesh.vertices[third] - mesh.vertices[a]
            out = out - axis * float(out @ axis)
            out = out / (np.linalg.norm(out) or 1.0)
            if reference is None:
                reference = out
            angles.append(math.atan2(float(np.cross(reference, out) @ axis),
                                     float(reference @ out)))
            # +1: the solid lies at increasing angle from this face.
            turns.append(1 if float(-normals[face] @ np.cross(axis, out)) > 0 else -1)
        # Back-to-back faces (two pieces' walls) share an angle: the one
        # whose solid lies behind comes first.
        order = sorted(range(len(faces)),
                       key=lambda i: (round(angles[i], 9), turns[i]))
        count = len(order)
        found = []
        for position, index in enumerate(order):
            partner = order[(position + turns[index]) % count]
            if turns[partner] == -turns[index] and index < partner:
                found.append((faces[index], faces[partner]))
        pairs[(a, b)] = found
    return pairs


def _signed_volume(mesh: trimesh.Trimesh) -> float:
    """Enclosed volume by the divergence theorem, without trimesh's mass
    properties (which divide by it for a centre of mass)."""
    import numpy as np

    a, b, c = (mesh.triangles[:, k] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def _encloses_something(mesh: trimesh.Trimesh) -> bool:
    """A valid volume (trimesh's ``is_volume`` test without its mass
    properties), or anything holding at least 0.0001 model units³."""
    volume = _signed_volume(mesh)
    return (mesh.is_watertight and mesh.is_winding_consistent and volume > 0) or abs(volume) >= 1e-4


def _drop_zero_volume_scraps(parts: list[trimesh.Trimesh]) -> tuple[list[trimesh.Trimesh], int]:
    """Drop bodies that enclose nothing: a few faces left where a cut or a
    Boolean meets a face edge-on. Only bodies that are not valid volumes and
    hold under 0.0001 model units³ go; every real piece, however small, is
    a closed volume and stays."""
    kept, dropped = [], 0
    for part in parts:
        components = split_mesh(part)
        good = [c for c in components if _encloses_something(c)]
        dropped += len(components) - len(good)
        if len(good) == len(components):
            kept.append(part)
        elif good:
            kept.append(trimesh.util.concatenate(good))
    return kept, dropped


def _discard_boolean_slivers(
    mesh: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, list[trimesh.Trimesh], int]:
    """Drop zero-thickness remnants emitted at coincident Boolean boundaries.

    A real detached feature is itself a valid volume with a finite volume
    relative to its own bounding box. Boolean slivers instead span an area or
    height while having almost no volume; retaining them exposes long, deep
    faces in a print. The test is deliberately local to each component, so
    small but solid features are not compared against the whole map patch.
    """
    components = split_mesh(mesh)
    retained = []
    discarded = 0
    for component in components:
        bounds_extent = component.bounds[1] - component.bounds[0]
        bounds_volume = float(bounds_extent[0] * bounds_extent[1] * bounds_extent[2])
        volume = abs(float(component.volume))
        is_sliver = (
            len(component.faces) < 4
            or (bounds_volume > 0.0 and volume / bounds_volume < 1e-6)
            or not component.is_volume
        )
        if is_sliver:
            discarded += 1
        else:
            retained.append(component)
    if not retained:
        return trimesh.Trimesh(), [], discarded
    return trimesh.util.concatenate(retained), retained, discarded


def _single_solid_validation(
    mesh: trimesh.Trimesh,
    *,
    components: list[trimesh.Trimesh] | None = None,
) -> tuple[dict, list[str]]:
    """Return topology checks for a manifold Boolean result.

    A Boolean union intentionally fuses intersecting/touching volumes but does
    not invent material between genuinely detached mapped features.  Detached
    closed volumes are therefore valid output; every resulting component must
    still be a printable watertight volume in its own right.
    """
    import numpy as np

    if components is None:
        components = split_mesh(mesh) if len(mesh.faces) else []
    areas = mesh.area_faces if len(mesh.faces) else np.array([])
    degenerate = int(np.count_nonzero(areas <= 1e-12))
    edge_counts = np.bincount(mesh.edges_unique_inverse) if len(mesh.edges) else np.array([])
    non_manifold = int(np.count_nonzero(edge_counts != 2))
    component_reports = [
        {
            "watertight": bool(component.is_watertight),
            "is_volume": bool(component.is_volume),
            "triangles": int(len(component.faces)),
        }
        for component in components
    ]
    report = {
        "watertight": bool(mesh.is_watertight),
        "connected_components": len(components),
        "disconnected_components": max(0, len(components) - 1),
        "component_validation": component_reports,
        "non_manifold_edges": non_manifold,
        "degenerate_faces": degenerate,
        # The manifold engine rejects intersecting output; is_volume also
        # checks winding and a closed physical volume.
        "is_volume": bool(mesh.is_volume),
        "self_intersections": "rejected_by_manifold_boolean",
    }
    if degenerate:
        # Manifold can emit vanishingly small triangles at a coincident input
        # boundary.  Removing them after the Boolean can open a valid shell;
        # retain the engine's closed result and surface this as diagnostics.
        report["warnings"] = ["degenerate_faces"]
    failures = []
    if not report["watertight"]:
        failures.append("not_watertight")
    if any(not component["watertight"] for component in component_reports):
        failures.append("component_not_watertight")
    if any(not component["is_volume"] for component in component_reports):
        failures.append("component_invalid_volume")
    if non_manifold:
        failures.append("non_manifold_edges")
    if not report["is_volume"]:
        failures.append("invalid_volume")
    return report, failures


def _close_terrain_surface(
    vertices, faces, boundary_edges, base_z: float | list[float]
) -> trimesh.Trimesh:
    """Close an upward-facing triangulated surface to a common flat base.

    Reusing the top triangulation for the bottom correctly handles concave
    outlines and holes; a centre fan does not.
    """
    import numpy as np
    if not faces:
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    top = np.asarray(vertices, dtype=float)
    top_faces = np.asarray(faces, dtype=int)
    # Normalise every top triangle to point upward before deriving its sides.
    cross_z = np.cross(
        top[top_faces[:, 1]] - top[top_faces[:, 0]],
        top[top_faces[:, 2]] - top[top_faces[:, 0]],
    )[:, 2]
    top_faces[cross_z < 0] = top_faces[cross_z < 0][:, [0, 2, 1]]
    count = len(top)
    bottom = top.copy()
    bottom[:, 2] = base_z
    all_faces = top_faces.tolist()
    all_faces.extend((top_faces[:, ::-1] + count).tolist())
    all_vertices = np.vstack((top, bottom))
    for first, second in boundary_edges:
        side_faces = [
            [first, first + count, second + count],
            [first, second + count, second],
        ]
        for side_face in side_faces:
            side = all_vertices[side_face]
            if np.linalg.norm(np.cross(
                side[1] - side[0], side[2] - side[0]
            )) > 1e-12:
                all_faces.append(side_face)
    return trimesh.Trimesh(
        vertices=all_vertices, faces=all_faces, process=False
    )


def _shared_index(indices: dict, lon: float, lat: float, suffix: tuple = ()):
    """The vertex already made at this lon/lat, or ``None``.

    Vertices are keyed by ``(round(lon, 12), round(lat, 12), *suffix)``. The
    same shared corner clipped from two DEM triangles can differ in the last
    bits, across a rounding boundary: look in the neighbouring cells too, or
    the surface gets a zero-width slit with walls down both sides.
    """
    for d_lon in (0.0, -1e-12, 1e-12):
        for d_lat in (0.0, -1e-12, 1e-12):
            index = indices.get((round(lon + d_lon, 12), round(lat + d_lat, 12), *suffix))
            if index is not None:
                return index
    return None


def _surface_boundary_edges(faces: list[list[int]]) -> list[tuple[int, int]]:
    counts: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    for face in faces:
        for first, second in zip(face, face[1:] + face[:1]):
            key = tuple(sorted((first, second)))
            counts[key] = counts.get(key, 0) + 1
            directed[key] = (first, second)
    return [directed[edge] for edge, count in counts.items() if count == 1]


def _lattice_pieces(geometry, zone, bbox, origin, cell_m: float):
    """Cut ``geometry`` on a fixed lon/lat lattice inside ``zone``.

    Returns the pieces (the lattice cells of the zone, clipped, and the rest
    of the geometry) or None when nothing is cut. Cells come from one lattice
    anchored on the patch, so pieces in neighbouring DEM triangles share
    their corners; the rest is snapped to the cell corners on its edge so no
    vertex sits on only one side of a shared edge.
    """
    import numpy as np
    import shapely
    from shapely.geometry import MultiPoint, box

    if zone is None or zone.is_empty or cell_m <= 0:
        return None
    zone = zone.intersection(geometry.envelope)
    if zone.is_empty:
        return None
    x0, y0 = lonlat_to_m(bbox.west, bbox.south, origin)
    x1, y1 = lonlat_to_m(bbox.west + 1e-3, bbox.south + 1e-3, origin)
    lon_step = cell_m * 1e-3 / (x1 - x0)
    lat_step = cell_m * 1e-3 / (y1 - y0)
    west, south, east, north = zone.bounds
    i0 = int(math.floor((west - bbox.west) / lon_step))
    i1 = int(math.ceil((east - bbox.west) / lon_step))
    j0 = int(math.floor((south - bbox.south) / lat_step))
    j1 = int(math.ceil((north - bbox.south) / lat_step))
    if (i1 - i0) * (j1 - j0) > 400_000:
        return None

    def lon(i):
        return bbox.west + i * lon_step

    def lat(j):
        return bbox.south + j * lat_step

    cells = np.asarray([
        box(lon(i), lat(j), lon(i + 1), lat(j + 1))
        for i in range(i0, i1) for j in range(j0, j1)
    ], dtype=object)
    cells = cells[shapely.intersects(cells, zone)]
    cells = cells[shapely.intersects(cells, geometry)]
    if len(cells) == 0:
        return None
    covered = shapely.coverage_union_all(cells)
    local = geometry.intersection(covered)
    pieces = []
    corners = []
    for cell, piece in zip(cells, shapely.intersection(cells, local)):
        if not piece.is_empty and piece.area > 0:
            pieces.append(piece)
            corners.extend(cell.exterior.coords[:-1])
    rest = geometry.difference(covered)
    if not rest.is_empty and rest.area > 0:
        rest = shapely.snap(rest, MultiPoint(corners), lon_step * 1e-6)
        pieces.append(rest)
    return pieces


def _surface_triangles(geometry):
    """Yield triangles whose union is the supplied clipped geometry."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    from shapely.ops import triangulate

    def polygons_in(value):
        if isinstance(value, Polygon):
            if not value.is_empty:
                yield value
            return
        for part in getattr(value, "geoms", ()):
            yield from polygons_in(part)

    for polygon in polygons_in(geometry):
        # A plain triangle (a terrain face wholly inside a surface, the
        # common case on large patches) is its own triangulation, which
        # comes out counter-clockwise.
        if not polygon.interiors and len(polygon.exterior.coords) == 4:
            if polygon.area > 1e-18:
                yield orient(polygon, 1.0)
            continue
        for candidate in triangulate(polygon):
            piece = candidate.intersection(polygon)
            for clipped in polygons_in(piece):
                if clipped.area <= 1e-18:
                    continue
                for triangle in triangulate(clipped):
                    if triangle.area > 1e-18 and clipped.covers(triangle):
                        yield triangle


def _append_profiled_triangles(
    geometry,
    origin,
    elevation_at,
    vertices: list[list[float]],
    faces: list[list[int]],
    indices: dict[tuple[float, float], int],
) -> None:
    """Append a triangulated surface, sharing vertices by lon/lat coordinate."""
    for triangle in _surface_triangles(geometry):
        face = []
        for lon, lat in list(triangle.exterior.coords)[:-1]:
            key = (round(lon, 12), round(lat, 12))
            index = _shared_index(indices, lon, lat)
            if index is None:
                index = len(vertices)
                indices[key] = index
                x, y = lonlat_to_m(lon, lat, origin)
                vertices.append([x, y, elevation_at(lon, lat)])
            face.append(index)
        if len(set(face)) == 3:
            faces.append(face)


def _connected_vertex_groups(faces: list[list[int]]) -> list[list[int]]:
    """Group the vertices of a triangulated surface into connected pieces."""
    parent: dict[int, int] = {}

    def find(index: int) -> int:
        parent.setdefault(index, index)
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for face in faces:
        root = find(face[0])
        for index in face[1:]:
            parent[find(index)] = root
    groups: dict[int, list[int]] = {}
    for index in list(parent):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


# Minimum material below any fixed-depth road or water insert.  This is a
# structural layer, unlike the small numerical clearance used by Booleans.
# Profiles set it in print terms (``minimum_subsurface_m``, the minimum wall
# at the chosen scale); MeshSettings has 1 m for direct mesher calls.
def _min_subsurface_m(defaults: MeshSettings | None) -> float:
    return float((defaults or NEUTRAL_SETTINGS).minimum_subsurface_m)


def _close_surface_to_profile(
    top_vertices: list[list[float]],
    faces: list[list[int]],
    bottom_elevations: list[float],
) -> trimesh.Trimesh:
    """Close a triangulated flat top against a matching profiled bottom."""
    import numpy as np

    top = np.asarray(top_vertices, dtype=float)
    top_faces = np.asarray(faces, dtype=int)
    bottom = top.copy()
    bottom[:, 2] = np.asarray(bottom_elevations, dtype=float)
    count = len(top)
    closed_faces = top_faces.tolist()
    closed_faces.extend((top_faces[:, ::-1] + count).tolist())
    for first, second in _surface_boundary_edges(top_faces.tolist()):
        closed_faces.extend([
            [first, first + count, second + count],
            [first, second + count, second],
        ])
    return trimesh.Trimesh(
        vertices=np.vstack((top, bottom)),
        faces=closed_faces,
        process=False,
    )


def _build_terrain_profiled_prism(
    polygon,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    height: float,
    color: list[int],
    scale: float = 1.0,
    *,
    flat_top_z: float | None = None,
    flat_bottom_z: float | None = None,
    top_offset=None,
    top_z_at=None,
    cell_m: float = 0.0,
    bottom_depth: float = 0.0,
) -> trimesh.Trimesh | None:
    """Build a DEM-bottom solid with a constant height or a flat top.

    ``top_offset(lon, lat)`` lifts a constant-height solid, as the rails on
    a railway raised onto a bridge ramp.

    ``top_z_at(lon, lat)`` gives a profiled top instead of a flat one (never
    below the terrain), as the fill under a bridge deck; ``cell_m`` cuts the
    top on the patch lattice so it can bend between DEM vertices.

    ``flat_bottom_z`` replaces the DEM-following bottom of a flat-top solid
    with a horizontal one; ``bottom_depth`` sinks the DEM-following bottom
    of a flat-top or profiled solid that far into the ground.
    """
    origin = _origin(bbox)
    top_vertices: list[list[float]] = []
    top_faces: list[list[int]] = []
    indices: dict[tuple[float, float], int] = {}
    terrain_values: list[float] = []
    profiled_pieces = []
    try:
        import numpy as np
        from scipy.spatial import Delaunay
        from shapely.geometry import Polygon

        dem_xy = np.asarray([
            lonlat_to_m(point["lon"], point["lat"], origin)
            for point in dem_points
        ])
        if (
            len(dem_points) >= 3
            and np.linalg.matrix_rank(dem_xy - dem_xy.mean(axis=0)) >= 2
        ):
            for face in Delaunay(dem_xy).simplices:
                samples = [dem_points[index] for index in face]
                dem_triangle = Polygon([
                    (point["lon"], point["lat"]) for point in samples
                ])
                clipped = polygon.intersection(dem_triangle)
                if not clipped.is_empty:
                    metric_face = [
                        lonlat_to_m(point["lon"], point["lat"], origin)
                        for point in samples
                    ]
                    pieces = (
                        _lattice_pieces(clipped, clipped, bbox, origin, cell_m)
                        if cell_m > 0 else None
                    ) or [clipped]
                    for piece in pieces:
                        profiled_pieces.append((piece, samples, metric_face))
    except Exception as exc:
        record("solids", exc, outcome=FALLBACK)
        profiled_pieces = []

    fallback_elevation = (
        min(float(point["elev"]) for point in dem_points) - min_elev
        if dem_points
        else 0.0
    )
    if not profiled_pieces:
        profiled_pieces = [(polygon, None, None)]

    for piece, samples, metric_face in profiled_pieces:
        def terrain_z(lon: float, lat: float) -> float:
            if samples is None or metric_face is None:
                return fallback_elevation
            x, y = lonlat_to_m(lon, lat, origin)
            (x1, y1), (x2, y2), (x3, y3) = metric_face
            denominator = (
                (y2 - y3) * (x1 - x3)
                + (x3 - x2) * (y1 - y3)
            )
            if abs(denominator) < 1e-12:
                return (
                    sum(float(point["elev"]) for point in samples) / 3.0
                    - min_elev
                )
            a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / denominator
            b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / denominator
            c = 1.0 - a - b
            return (
                sum(
                    weight * float(point["elev"])
                    for weight, point in zip((a, b, c), samples)
                )
                - min_elev
            )

        def top_z(lon: float, lat: float) -> float:
            elevation = terrain_z(lon, lat)
            if top_offset is not None:
                elevation += top_offset(lon, lat)
            terrain_values.append(elevation)
            if top_z_at is not None:
                return max(float(top_z_at(lon, lat)), elevation + 0.05)
            return (
                flat_top_z
                if flat_top_z is not None
                else elevation + height
            )

        _append_profiled_triangles(
            piece,
            origin,
            top_z,
            top_vertices,
            top_faces,
            indices,
        )
    if not top_faces:
        return None
    mesh = (
        _close_surface_to_profile(
            top_vertices,
            top_faces,
            [value - bottom_depth for value in terrain_values]
            if flat_bottom_z is None
            else [flat_bottom_z] * len(top_vertices),
        )
        if flat_top_z is not None or top_z_at is not None
        else _close_profiled_surface(
            top_vertices, top_faces, thickness=height
        )
    )
    mesh.merge_vertices()
    mesh.fix_normals()
    mesh.visual.face_colors = color
    mesh.metadata["terrain_min_m"] = min(terrain_values)
    mesh.metadata["terrain_max_m"] = max(terrain_values)
    mesh.metadata["terrain_delta_m"] = (
        max(terrain_values) - min(terrain_values)
    )
    mesh.apply_scale(scale)
    return mesh


def _merge_building_assembly(
    meshes: list[trimesh.Trimesh],
) -> trimesh.Trimesh | None:
    """Fuse a building's above-ground geometry and foundation into one solid."""
    meshes = [mesh for mesh in meshes if mesh is not None and not mesh.is_empty]
    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0]
    try:
        merged = trimesh.boolean.union(meshes, engine="manifold")
        merged.fix_normals(multibody=True)
        if merged.is_empty or not merged.is_watertight or not merged.is_volume:
            raise ValueError("building assembly union is not a closed volume")
    except Exception as exc:
        record("buildings", exc, outcome=FALLBACK)
        logger.warning(
            "Could not merge building geometry with its foundation; "
            "keeping separate closed shells"
        )
        merged = trimesh.util.concatenate(meshes)
    merged.visual.face_colors = PART_COLORS["building"]
    return merged


def _close_profiled_surface(
    vertices: list[list[float]],
    faces: list[list[int]],
    thickness: float,
) -> trimesh.Trimesh:
    """Close a triangulated top with a parallel, constant-thickness bottom."""
    import numpy as np

    top = np.asarray(vertices, dtype=float)
    top_faces = np.asarray(faces, dtype=int)
    count = len(top)
    bottom = top.copy()
    bottom[:, 2] -= thickness
    closed_faces = top_faces.tolist()
    closed_faces.extend((top_faces[:, ::-1] + count).tolist())
    for first, second in _surface_boundary_edges(top_faces.tolist()):
        closed_faces.extend([
            [first, first + count, second + count],
            [first, second + count, second],
        ])
    return trimesh.Trimesh(
        vertices=np.vstack((top, bottom)),
        faces=closed_faces,
        process=False,
    )


def _grid_pieces(footprint, origin, cell_m: float):
    """Cut a footprint into grid cells so a profiled top can bend."""
    import numpy as np
    import shapely
    from shapely.geometry import box

    if footprint.is_empty or cell_m <= 0:
        return [footprint]
    west, south, east, north = footprint.bounds
    x0, y0 = lonlat_to_m(west, south, origin)
    x1, y1 = lonlat_to_m(east, north, origin)
    lon_per_m = (east - west) / max(x1 - x0, 1e-9)
    lat_per_m = (north - south) / max(y1 - y0, 1e-9)
    columns = max(1, int(math.ceil((x1 - x0) / cell_m)))
    rows = max(1, int(math.ceil((y1 - y0) / cell_m)))
    if columns * rows > 400_000:
        return [footprint]
    # Cells on a fixed lattice from the origin, so neighbouring footprints
    # share cell corners.
    first_x = math.floor(x0 / cell_m)
    first_y = math.floor(y0 / cell_m)
    cells = []
    for i in range(columns + 1):
        for j in range(rows + 1):
            cx = (first_x + i) * cell_m
            cy = (first_y + j) * cell_m
            lon_a = west + (cx - x0) * lon_per_m
            lat_a = south + (cy - y0) * lat_per_m
            cells.append(box(
                lon_a, lat_a, lon_a + cell_m * lon_per_m, lat_a + cell_m * lat_per_m
            ))
    cells = np.asarray(cells, dtype=object)
    hits = shapely.intersects(cells, footprint)
    pieces = []
    for cell in cells[hits]:
        piece = cell.intersection(footprint)
        if not piece.is_empty and piece.area > 0:
            pieces.append(piece)
    return pieces or [footprint]
