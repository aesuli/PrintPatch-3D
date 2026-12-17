"""Walls, fences, hedges and water structures (weirs, dams, piers)."""
from __future__ import annotations

import trimesh

from .dem import _local_dem_interpolator
from .features import (_is_mapped_barrier, _is_water_structure, _wall_height_m,
                       _water_structure_footprint_geometry, _water_structure_height_m)
from .geo import BBoxMetrics, _origin
from .measurements import parse_osm_length
from .parts import _feature_geometry, _feature_tags, PART_COLORS
from .scene import SceneFeature
from .solids import (_append_profiled_triangles, _build_terrain_profiled_prism,
                     _close_terrain_surface, _surface_boundary_edges)
from .geometry_errors import record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS


def build_wall_mesh(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    scale: float = 1.0,
    render_defaults: MeshSettings | None = None,
) -> trimesh.Trimesh | None:
    """Extrude a wall whose bottom and top follow the terrain profile."""
    tags = _feature_tags(feature)
    if not _is_mapped_barrier(tags):
        return None

    geom = _feature_geometry(feature)
    if geom.get("type") not in ("Polygon", "MultiPolygon"):
        return None
    coords = geom.get("coordinates")
    if not coords:
        return None
    try:
        from shapely.geometry import shape
        polygon = shape(geom)
        if polygon.is_empty or polygon.geom_type not in ("Polygon", "MultiPolygon"):
            return None
    except Exception as exc:
        record("walls", exc, feature)
        return None

    height = _wall_height_m(tags, render_defaults)
    if height <= 0:
        return None
    return _build_terrain_profiled_prism(
        polygon,
        bbox,
        dem_points,
        min_elev,
        height,
        PART_COLORS["wall"],
        scale,
    )


def build_water_structure_mesh(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    relief_floor: float,
    water_geometry=None,
    water_levels=None,
    scale: float = 1.0,
    surface_depth_mode: str = "fixed",
    surface_depth_m: float = 5.0,
    render_defaults: MeshSettings | None = None,
) -> trimesh.Trimesh | None:
    """Extrude a pier, breakwater, or similar water-edge structure."""
    tags = _feature_tags(feature)
    if not _is_water_structure(tags):
        return None

    geom = _feature_geometry(feature)
    if geom.get("type") not in (
        "Polygon", "MultiPolygon", "LineString", "MultiLineString"
    ):
        return None
    try:
        from shapely.geometry import shape

        polygon = _water_structure_footprint_geometry(
            shape(geom), tags, render_defaults
        )
        if polygon.is_empty or polygon.geom_type not in ("Polygon", "MultiPolygon"):
            return None
    except Exception as exc:
        record("structures", exc, feature)
        return None

    height = _water_structure_height_m(tags, render_defaults)
    min_height = parse_osm_length(tags.get("min_height")) or 0.0
    if height <= min_height:
        return None
    origin = _origin(bbox)
    ground_z = _local_dem_interpolator(origin, dem_points, min_elev)

    water_levels = water_levels or []

    def support_z(lon: float, lat: float) -> float:
        """Return the visible terrain/water surface below the structure."""
        from shapely.geometry import Point

        point = Point(lon, lat)
        for water_polygon, level in water_levels:
            if water_polygon.covers(point):
                return float(level) - min_elev - float(
                    (render_defaults or NEUTRAL_SETTINGS).water_structure_water_recess_m
                )
        if water_geometry is not None and water_geometry.covers(point):
            return ground_z(lon, lat) - float(
                (render_defaults or NEUTRAL_SETTINGS).water_structure_water_recess_m
            )
        return ground_z(lon, lat)

    # Introduce water-edge vertices before triangulation. Both sides then use
    # the recessed water elevation on their shared edge, matching the terrain
    # bank transition rather than spanning straight across it.
    profile_regions = [polygon]
    if water_geometry is not None and not water_geometry.is_empty:
        wet = polygon.intersection(water_geometry)
        dry = polygon.difference(water_geometry)
        profile_regions = [
            region for region in (wet, dry)
            if region is not None and not region.is_empty
        ]

    top_vertices: list[list[float]] = []
    top_faces: list[list[int]] = []
    indices: dict[tuple[float, float], int] = {}

    for region in profile_regions:
        _append_profiled_triangles(
            region,
            origin,
            lambda lon, lat: support_z(lon, lat) + height,
            top_vertices,
            top_faces,
            indices,
        )
    if not top_faces:
        return None
    # Structures stand on their locally resolved terrain/water support.  They
    # are not recessed ground surfaces, so surface-depth settings must not
    # turn them into deep columns or make them depend on an underlay.
    base_z = [
        float(vertex[2]) - (height - min_height)
        for vertex in top_vertices
    ]
    mesh = _close_terrain_surface(
        top_vertices,
        top_faces,
        _surface_boundary_edges(top_faces),
        base_z,
    )
    mesh.merge_vertices()
    mesh.fix_normals()
    mesh.visual.face_colors = PART_COLORS["structure"]
    mesh.apply_scale(scale)
    return mesh
