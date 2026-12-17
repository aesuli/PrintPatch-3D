"""Surface zones (roads, water, railways) and the solids and recesses cut for them."""
from __future__ import annotations

import trimesh

from .dem import _add_patch_corners
from .features import (_base_floor, _bridge_family, _is_active_travel, _is_crossing,
                       _is_flowing_water, _is_railway_feature, _is_surface_aeroway,
                       _is_surface_parking, _is_surface_water, _is_water_structure,
                       _print_tolerance_m, _railway_omission_reason,
                       _road_vertical_kind, thin_line_policy,
                       _water_structure_footprint_geometry, _waterway_width_m)
from .geo import (BBoxMetrics, _expand_outline, feature_step_m, _geometry_to_lonlat,
                  _geometry_to_metric, lonlat_to_m, _origin)
from .parts import _feature_geometry, _feature_tags, LANDCOVER_PARTS, PART_COLORS, split_mesh
from .scene import Scene, SceneFeature
from .solids import (_close_terrain_surface, _connected_vertex_groups, _lattice_pieces,
                     _min_subsurface_m, _shared_index, _surface_boundary_edges, _surface_triangles,
                     unpinch)
from .transport import (_inferred_sidewalk_geometry, _junction_fillets,
                        _line_endpoints_for_mesh, _railway_surface_geometry,
                        _road_network_node_arms, _road_network_node_degrees,
                        _road_network_node_widths, _road_surface_geometry)
from .water import (_coast_band_m, _flat_water_components, _sea_datum_m,
                    _sea_inside_patch, _shore_constraint_points, _smoothstep)
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS


def _close_narrow_gaps(geometry, width_m: float, origin, patch):
    """Fill gaps and holes narrower than ``width_m`` in a lon/lat geometry.

    A morphological closing in local metres, clipped to the patch; returns
    the closed geometry and the area added (m²).
    """
    if width_m <= 0 or geometry is None or geometry.is_empty:
        return geometry, 0.0
    metric = _geometry_to_metric(geometry, origin)
    closed = metric.buffer(width_m / 2.0, quad_segs=8).buffer(-width_m / 2.0, quad_segs=8)
    closed = closed.union(metric)
    added = closed.area - metric.area
    if added <= 1e-6 * max(metric.area, 1.0):
        return geometry, 0.0
    return _geometry_to_lonlat(closed, origin).intersection(patch), added


def _surface_zones(
    bbox: BBoxMetrics,
    scene: Scene,
    *,
    include_roads: bool = True,
    include_water: bool = True,
    include_sea: bool = True,
    include_rivers: bool = True,
    include_lakes: bool = True,
    include_railways: bool = True,
    include_structures: bool = True,
    render_defaults: MeshSettings | None = None,
) -> dict:
    """Return non-overlapping clipped polygons for surface feature families."""
    scene = scene
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    patch = box(bbox.west, bbox.south, bbox.east, bbox.north)
    road_node_widths = _road_network_node_widths(scene, render_defaults)
    road_node_degrees = _road_network_node_degrees(scene)
    road_node_arms = _road_network_node_arms(scene, render_defaults)
    bridge_transition_endpoints = {
        tuple(round(float(value), 10) for value in coordinate[:2])
        for feature in scene.features
        if _bridge_family(feature.tags) is not None
        for coordinate in _line_endpoints_for_mesh(feature)
    }
    still_water = []
    flowing_water = []
    roads = []
    sidewalks = []
    # Mapped pedestrian areas are authoritative surface footprints, unlike a
    # buffered centreline footway or an inferred roadside band.  Keep them
    # separate until precedence is resolved below.
    pedestrian_areas = []
    railways = []
    trams = []
    water_structures = []
    coastlines = []
    for feature in scene.features:
        tags = feature.tags
        try:
            source_geom = shape(feature.geometry)
        except Exception as exc:
            record("surfaces", exc, feature)
            continue
        if (
            include_water
            and include_sea
            and feature.rule.scene_type == "Coastline"
        ):
            if source_geom.geom_type == "LineString":
                coastlines.append(source_geom)
            elif source_geom.geom_type == "MultiLineString":
                coastlines.extend(source_geom.geoms)
            continue
        geom = source_geom.intersection(patch)
        if geom.is_empty:
            continue
        if (
            include_structures
            and feature.rule.family == "structure"
            and _is_water_structure(tags)
        ):
            footprint = _water_structure_footprint_geometry(
                geom, tags, render_defaults
            )
            footprint = footprint.intersection(patch)
            if not footprint.is_empty:
                water_structures.append(footprint)
        is_water = (
            feature.rule.family == "water" and _is_surface_water(tags)
        )
        if include_water and is_water:
            is_flowing = _is_flowing_water(tags)
            if (is_flowing and not include_rivers) or (
                not is_flowing and not include_lakes
            ):
                continue
            if geom.geom_type in ("LineString", "MultiLineString"):
                # Buffered in metres: degrees of latitude and longitude differ.
                # Simplified to a tenth of a millimetre on the print: the
                # round joins carry far more vertices than show, and each
                # one splits the terrain triangles it crosses.
                line_origin = (geom.centroid.x, geom.centroid.y)
                geom = _geometry_to_lonlat(
                    _geometry_to_metric(geom, line_origin).buffer(
                        _waterway_width_m(tags, render_defaults) / 2.0,
                    ).simplify(_print_tolerance_m(render_defaults)),
                    line_origin,
                ).intersection(patch)
            (flowing_water if is_flowing else still_water).append(geom)
        elif feature.rule.family == "road" and _is_crossing(tags):
            continue
        elif (
            include_railways
            and feature.rule.family == "railway"
            and _is_railway_feature(tags)
            and _railway_omission_reason(tags) is None
        ):
            geom = _railway_surface_geometry(
                geom, tags, render_defaults,
                flat_endpoint_coordinates=bridge_transition_endpoints,
            ).intersection(patch)
            railways.append(geom)
            if tags.get("railway") == "tram":
                trams.append(geom)
        elif (
            include_roads
            and feature.rule.family == "road"
            and _is_active_travel(tags)
            and _road_vertical_kind(tags) == "surface"
        ):
            sidewalk_mode = (render_defaults or NEUTRAL_SETTINGS).sidewalks
            steps_policy = (render_defaults or NEUTRAL_SETTINGS).steps
            if sidewalk_mode != "off" and not (
                tags.get("highway") == "steps" and steps_policy == "omit"
            ):
                surface = _road_surface_geometry(
                    geom, tags, render_defaults,
                    flat_endpoint_coordinates=bridge_transition_endpoints,
                    node_widths_m=road_node_widths,
                    node_degrees=road_node_degrees,
                    node_arms=road_node_arms,
                ).intersection(patch)
                sidewalks.append(surface)
                if geom.geom_type in ("Polygon", "MultiPolygon"):
                    pedestrian_areas.append(surface)
        elif (
            include_roads
            and feature.rule.family == "road"
            and (
                _is_surface_parking(tags)
                or _is_surface_aeroway(tags)
                or (
                    tags.get("highway")
                    and _road_vertical_kind(tags) == "surface"
                )
            )
        ):
            if tags.get("highway") or _is_surface_aeroway(tags):
                geom = _road_surface_geometry(
                    geom, tags, render_defaults,
                    flat_endpoint_coordinates=bridge_transition_endpoints,
                    node_widths_m=road_node_widths,
                    node_degrees=road_node_degrees,
                    node_arms=road_node_arms,
                ).intersection(patch)
            roads.append(geom)
            sidewalk_mode = (render_defaults or NEUTRAL_SETTINGS).sidewalks
            if (
                tags.get("highway")
                and sidewalk_mode in {"infer_tagged", "infer_all"}
            ):
                inferred = _inferred_sidewalk_geometry(
                    source_geom,
                    tags,
                    render_defaults,
                    infer_all=sidewalk_mode == "infer_all",
                )
                if inferred is not None and not inferred.is_empty:
                    sidewalks.append(inferred.intersection(patch))

    sea_geom = (
        _sea_inside_patch(patch, coastlines)
        if include_water and include_sea
        else None
    )
    still_water_geom = unary_union(still_water) if still_water else None
    flowing_water_geom = unary_union(flowing_water) if flowing_water else None
    # Widened families also close the strips between their own features
    # that are narrower than the minimum wall (a dual carriageway's median).
    merged_m2: dict[str, float] = {}
    zone_origin = ((bbox.west + bbox.east) / 2.0, (bbox.south + bbox.north) / 2.0)

    def merged(geometry, family):
        if geometry is None or geometry.is_empty or thin_line_policy(family, render_defaults) != "exaggerate":
            return geometry
        closed, added = _close_narrow_gaps(
            geometry, float((render_defaults or NEUTRAL_SETTINGS).minimum_wall_m or 0.0), zone_origin, patch)
        merged_m2[family] = merged_m2.get(family, 0.0) + added
        return closed

    flowing_water_geom = merged(flowing_water_geom, "waterways")
    water_parts = [
        geometry
        for geometry in (still_water_geom, flowing_water_geom, sea_geom)
        if geometry is not None and not geometry.is_empty
    ]
    water_geom = unary_union(water_parts) if water_parts else None
    # Keep the uncut water geometries as elevation references for structures,
    # then give the structure footprint highest priority in the printable
    # surface partition. This is the same no-overlap model used for roads.
    water_support_geom = water_geom
    still_water_support_geom = still_water_geom
    flowing_water_support_geom = flowing_water_geom
    sea_support_geom = sea_geom
    structure_geom = (
        unary_union(water_structures) if water_structures else None
    )

    def without_structures(geometry):
        if (
            geometry is None
            or geometry.is_empty
            or structure_geom is None
            or structure_geom.is_empty
        ):
            return geometry
        return geometry.difference(structure_geom)

    water_geom = without_structures(water_geom)
    still_water_geom = without_structures(still_water_geom)
    flowing_water_geom = without_structures(flowing_water_geom)
    sea_geom = without_structures(sea_geom)
    railway_geom = merged(unary_union(railways) if railways else None, "railways")
    railway_geom = without_structures(railway_geom)
    if (
        railway_geom is not None
        and not railway_geom.is_empty
        and water_geom is not None
    ):
        railway_geom = railway_geom.difference(water_geom)
    road_geom = merged(unary_union(roads) if roads else None, "roads")
    # Footways and sidewalk bands are the roads family's walking surfaces.
    sidewalk_geom = merged(unary_union(sidewalks) if sidewalks else None, "roads")
    corner_radius = float(
        (render_defaults or NEUTRAL_SETTINGS).junction_corner_radius_m
    )
    if corner_radius > 0 and include_roads and (
        road_geom is not None or sidewalk_geom is not None
    ):
        from shapely.geometry import Point as _Point

        junctions = [
            (lon, lat, road_node_widths.get((lon, lat), 0.0) / 2.0 + corner_radius)
            for (lon, lat), degree in road_node_degrees.items()
            if degree >= 3 and patch.covers(_Point(lon, lat))
        ]
        bridge_decks = [
            _road_surface_geometry(
                shape(feature.geometry), feature.tags, render_defaults,
                flat_endpoint_coordinates=bridge_transition_endpoints,
                node_widths_m=road_node_widths,
                node_degrees=road_node_degrees,
                node_arms=road_node_arms,
            )
            for feature in scene.features
            if _bridge_family(feature.tags) == "road"
        ]
        keep_out = unary_union(bridge_decks) if bridge_decks else None
        origin = ((bbox.west + bbox.east) / 2.0, (bbox.south + bbox.north) / 2.0)
        road_geom = _junction_fillets(
            road_geom, junctions, corner_radius, origin, keep_out
        )
        sidewalk_width = float(
            (render_defaults or NEUTRAL_SETTINGS).default_sidewalk_width_m
        )
        sidewalk_geom = _junction_fillets(
            sidewalk_geom,
            [(lon, lat, reach + sidewalk_width) for lon, lat, reach in junctions],
            corner_radius, origin, keep_out,
        )
    road_geom = without_structures(road_geom)
    # A surface tram overlapping a carriageway is embedded infrastructure:
    # the road owns the shared top surface instead of being cut away for a
    # second, vertically offset track bed. Segregated tram sections remain
    # ordinary railway inserts.
    embedded_tram_geom = None
    if trams and road_geom is not None and not road_geom.is_empty:
        embedded_tram_geom = unary_union(trams).intersection(road_geom)
        if railway_geom is not None and not embedded_tram_geom.is_empty:
            railway_geom = railway_geom.difference(embedded_tram_geom)
    if road_geom is not None and not road_geom.is_empty:
        higher_priority = [
            geometry
            for geometry in (water_geom, railway_geom)
            if geometry is not None and not geometry.is_empty
        ]
        if higher_priority:
            road_geom = road_geom.difference(unary_union(higher_priority))
    pedestrian_priority_geom = (
        unary_union(pedestrian_areas) if pedestrian_areas else None
    )
    pedestrian_priority_geom = without_structures(pedestrian_priority_geom)
    if pedestrian_priority_geom is not None and not pedestrian_priority_geom.is_empty:
        # A mapped pedestrian/plaza polygon beats a generic
        # buffered carriageway. Water and rail retain their established priority.
        area_blockers = [
            geometry for geometry in (water_geom, railway_geom)
            if geometry is not None and not geometry.is_empty
        ]
        if area_blockers:
            pedestrian_priority_geom = pedestrian_priority_geom.difference(
                unary_union(area_blockers)
            )
        if road_geom is not None and not road_geom.is_empty:
            road_geom = road_geom.difference(pedestrian_priority_geom)
    sidewalk_geom = without_structures(sidewalk_geom)
    if sidewalk_geom is not None and not sidewalk_geom.is_empty:
        # Carriageway owns their shared edge/area; water and rail retain the
        # existing higher precedence for all ground-level transport surfaces.
        blockers = [geometry for geometry in (water_geom, railway_geom, road_geom)
                    if geometry is not None and not geometry.is_empty]
        if blockers:
            sidewalk_geom = sidewalk_geom.difference(unary_union(blockers))
    return {
        "water": (
            water_geom
            if water_geom is not None and not water_geom.is_empty
            else None
        ),
        "still_water": (
            still_water_geom
            if still_water_geom is not None and not still_water_geom.is_empty
            else None
        ),
        "flowing_water": (
            flowing_water_geom
            if flowing_water_geom is not None and not flowing_water_geom.is_empty
            else None
        ),
        "sea": sea_geom if sea_geom is not None and not sea_geom.is_empty else None,
        "road": (
            road_geom
            if road_geom is not None and not road_geom.is_empty
            else None
        ),
        "sidewalk": (
            sidewalk_geom
            if sidewalk_geom is not None and not sidewalk_geom.is_empty
            else None
        ),
        "railway": (
            railway_geom
            if railway_geom is not None and not railway_geom.is_empty
            else None
        ),
        "embedded_tram": (
            embedded_tram_geom
            if embedded_tram_geom is not None and not embedded_tram_geom.is_empty
            else None
        ),
        "water_structure": (
            structure_geom
            if structure_geom is not None and not structure_geom.is_empty
            else None
        ),
        "merged_m2": merged_m2,
        # Elevation-only references retain the water below the punched-out
        # structure footprint; they are never emitted as overlapping solids.
        "water_support": water_support_geom,
        "still_water_support": still_water_support_geom,
        "flowing_water_support": flowing_water_support_geom,
        "sea_support": sea_support_geom,
    }


_RAISED_CATEGORY_FAMILY = {
    "road": "road", "sidewalk": "road", "railway": "railway",
}


# Flat-underside solids whose top follows the ground, so a long one climbing
# a slope is cut into pieces (still water is level already).
_SEGMENTED_FLAT_CATEGORIES = frozenset({"road", "sidewalk", "railway", "water_flow"})


def _rise_regions(elevations, faces, neighbours, limit_m: float) -> list[int]:
    """Group DEM triangles into connected regions spanning at most ``limit_m``.

    Grown from the lowest unassigned triangle; a triangle joins while the
    region's elevation range stays within the limit.  Built from the DEM
    alone, so the inserts and their (offset) terrain holes are cut along the
    same triangle edges, and each hole piece reaches below its insert piece.
    """
    from collections import deque

    import numpy as np

    corners = np.asarray(elevations, dtype=float)[np.asarray(faces, dtype=int)]
    low, high = corners.min(axis=1), corners.max(axis=1)
    region = [-1] * len(faces)
    label = 0
    for seed in np.argsort(low, kind="stable").tolist():
        if region[seed] >= 0:
            continue
        region[seed] = label
        bottom, top = low[seed], high[seed]
        queue = deque([seed])
        while queue:
            for neighbour in neighbours[queue.popleft()]:
                neighbour = int(neighbour)
                if neighbour < 0 or region[neighbour] >= 0:
                    continue
                if max(top, high[neighbour]) - min(bottom, low[neighbour]) > limit_m:
                    continue
                region[neighbour] = label
                bottom, top = min(bottom, low[neighbour]), max(top, high[neighbour])
                queue.append(neighbour)
        label += 1
    return region


def _build_surface_meshes(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    scene: Scene,
    *,
    include_roads: bool = True,
    include_water: bool = True,
    include_sea: bool = True,
    include_rivers: bool = True,
    include_lakes: bool = True,
    include_railways: bool = True,
    include_structures: bool = True,
    surface_depth_mode: str = "fixed",
    surface_depth_m: float = 5.0,
    render_defaults: MeshSettings | None = None,
    terrain_geometry=None,
    relief_floor_override: float | None = None,
    preserve_water_categories: bool = False,
    assembly_vertical_gap_m: float = 0.0,
    expand_by_m: float = 0.0,
    lower_by_m: float = 0.0,
    surface_raise=None,
) -> dict[str, trimesh.Trimesh]:
    """Tessellate independently specified terrain or surface solid meshes.

    ``surface_raise`` (a ``TransportProfile``) lifts road, sidewalk and
    railway tops onto the bridge ramps solved for the network.

    ``terrain_geometry`` is supplied only when making the initial patch
    solid. Feature geometry is never used to split that terrain surface.

    ``expand_by_m`` and ``lower_by_m`` build the matching terrain holes instead
    of the inserts: outlines are offset horizontally and undersides are lowered
    independently.
    """
    scene = scene
    import numpy as np
    import shapely
    from scipy.spatial import Delaunay
    from shapely.geometry import Point, Polygon, box
    from shapely.ops import triangulate, unary_union

    source_points = list(dem_points)
    min_elev = min(float(point["elev"]) for point in source_points)
    origin = _origin(bbox)
    patch = box(bbox.west, bbox.south, bbox.east, bbox.north)
    zones = _surface_zones(
        bbox,
        scene,
        include_roads=include_roads,
        include_water=include_water,
        include_sea=include_sea,
        include_rivers=include_rivers,
        include_lakes=include_lakes,
        include_railways=include_railways,
        include_structures=include_structures,
        render_defaults=render_defaults,
    )
    water = zones.get("water")
    road = zones.get("road")
    sidewalk = zones.get("sidewalk")
    railway = zones.get("railway")
    flat_water_parts = [
        geometry
        for geometry in (zones.get("still_water"), zones.get("sea"))
        if geometry is not None and not geometry.is_empty
    ]
    flat_water = unary_union(flat_water_parts) if flat_water_parts else None
    flowing_water = zones.get("flowing_water")
    if (flowing_water is not None and flat_water is not None
            and not flat_water.is_empty):
        flowing_water = flowing_water.difference(flat_water)
    render_defaults = render_defaults or NEUTRAL_SETTINGS
    flat_levels = _flat_water_components(
        flat_water, source_points, zones.get("sea_support"),
        _sea_datum_m(render_defaults),
    )
    shore_points = _shore_constraint_points(
        flat_levels, feature_step_m(bbox, max(0.5, bbox.dem_res_m / 2.0)),
        float(render_defaults.still_water_recess_m),
    )
    # Shore constraints replace a coincident coarse DEM sample so Delaunay
    # cannot retain a contradictory elevation at the same XY coordinate.
    shore_keys = {
        (round(point["lon"], 12), round(point["lat"], 12))
        for point in shore_points
    }
    constrained_source = [
        point for point in source_points
        if (round(point["lon"], 12), round(point["lat"], 12)) not in shore_keys
    ] + shore_points
    points = _add_patch_corners(bbox, constrained_source)
    xy = np.asarray([
        lonlat_to_m(point["lon"], point["lat"], origin) for point in points
    ])
    if len(points) < 3 or np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
        mean_elev = sum(float(p["elev"]) for p in points) / len(points)
        points = [
            {"lon": bbox.west, "lat": bbox.south, "elev": mean_elev},
            {"lon": bbox.east, "lat": bbox.south, "elev": mean_elev},
            {"lon": bbox.east, "lat": bbox.north, "elev": mean_elev},
            {"lon": bbox.west, "lat": bbox.north, "elev": mean_elev},
        ]
        xy = np.asarray([
            lonlat_to_m(point["lon"], point["lat"], origin) for point in points
        ])

    triangulation = Delaunay(xy)
    source_faces = triangulation.simplices.tolist()
    # Flat undersides: inserts are cut where the ground under them climbs
    # more than the segment rise (vertices are not shared across regions).
    flat_segment_rise_m = float((render_defaults or NEUTRAL_SETTINGS).flat_segment_rise_m)
    face_regions = (
        _rise_regions([point["elev"] for point in points], source_faces,
                      triangulation.neighbors, flat_segment_rise_m)
        if surface_depth_mode == "flat_fixed" and flat_segment_rise_m > 0
        and terrain_geometry is None
        else None
    )
    category_geometries = {
        "road": road,
        "sidewalk": sidewalk,
        "railway": railway,
        "water_flat": flat_water,
        "water_flow": flowing_water,
    }
    # Land-cover insets (resolved by landcover.py, roads and water already
    # cut out): flush with the ground, ``landcover_depth_m`` thick.
    depth = (render_defaults or NEUTRAL_SETTINGS).landcover_depth_m
    landcover_depth_m = float(depth) if depth is not None else 0.5
    # The pass that builds the terrain itself skips them: their tops are the
    # ground, so they cannot lower the floor, and only the terrain is used.
    if terrain_geometry is None:
        for part_name, geometry in ((render_defaults or NEUTRAL_SETTINGS).landcover_insets or {}).items():
            category_geometries[part_name] = geometry
    if expand_by_m > 0:
        category_geometries = {
            category: _expand_outline(geometry, expand_by_m, origin, patch)
            for category, geometry in category_geometries.items()
            if geometry is not None and not geometry.is_empty
        }
    if terrain_geometry is not None:
        category_geometries["terrain"] = terrain_geometry
    depths = {
        "terrain": 0.0,
        "road": float(render_defaults.road_recess_m),
        "sidewalk": float(render_defaults.road_recess_m) - (
            float(render_defaults.sidewalk_curb_reveal_m)
            if render_defaults.sidewalk_style in {"curb", "raised"}
            else 0.0
        ),
        "railway": float(render_defaults.railway_offset_m),
        "water_flat": float(render_defaults.still_water_recess_m),
        "water_flow": float(render_defaults.flowing_water_recess_m),
        **{name: 0.0 for name in LANDCOVER_PARTS},
    }
    surfaces: dict[str, tuple[list[list[float]], list[list[int]], dict]] = {}
    for category, geometry in category_geometries.items():
        if geometry is not None and not geometry.is_empty:
            surfaces[category] = ([], [], {})
            shapely.prepare(geometry)
    # Where the network raises a ground insert onto a ramp, cut it on a
    # fine lattice so its top follows the ramp instead of folding across
    # the few outline vertices of a DEM triangle.
    category_pieces = {}
    if surface_raise is not None:
        for category, family in _RAISED_CATEGORY_FAMILY.items():
            geometry = category_geometries.get(category)
            if (
                geometry is None or geometry.is_empty
                or not surface_raise.raises(family)
            ):
                continue
            pieces = _lattice_pieces(
                geometry, surface_raise.raised_zone(family), bbox, origin,
                float(render_defaults.raised_surface_cell_m),
            )
            if pieces is not None:
                from shapely.strtree import STRtree

                category_pieces[category] = (STRtree(pieces), pieces, {})

    # A river that reaches the sea takes the sea surface at the mouth and
    # returns to its own recessed level over the coastal blend band, so the
    # two water surfaces meet without a step.
    sea_support = zones.get("sea_support")
    sea_datum = _sea_datum_m(render_defaults)
    mouth_band = _coast_band_m(
        float(render_defaults.coast_bank_blend_distance_m),
        bbox.dem_res_m,
    )
    mouth_sea_m = None
    if (
        "water_flow" in surfaces
        and sea_datum is not None
        and mouth_band > 0
        and sea_support is not None
        and not sea_support.is_empty
    ):
        import shapely

        mouth_sea_m = _geometry_to_metric(sea_support, origin)
        mouth_surface_z = (
            sea_datum - float(render_defaults.still_water_recess_m)
            - min_elev
        )

    def river_elevation(lon: float, lat: float, own_z: float) -> float:
        x, y = lonlat_to_m(lon, lat, origin)
        distance = mouth_sea_m.distance(Point(x, y))
        weight = float(_smoothstep(distance / mouth_band))
        return mouth_surface_z * (1.0 - weight) + own_z * weight

    # The lattice leaves the rest of a raised category as one piece (a whole
    # road network): DEM triangles are intersected with its tile, not all of
    # it (see _near). Tiles are 16 usual triangles wide.
    corners = np.asarray([[(points[i]["lon"], points[i]["lat"]) for i in face]
                          for face in source_faces]) if source_faces else np.zeros((0, 3, 2))
    tile_size = (16.0 * float(np.percentile(np.ptp(corners, axis=1).max(axis=1), 99))
                 if len(corners) else 0.0)

    for face_index, face in enumerate(source_faces):
        face_points = [points[index] for index in face]
        source_polygon = Polygon([
            (point["lon"], point["lat"]) for point in face_points
        ]).intersection(patch)
        if source_polygon.is_empty:
            continue
        metric_face = [
            lonlat_to_m(point["lon"], point["lat"], origin)
            for point in face_points
        ]

        def elevation(lon: float, lat: float) -> float:
            x, y = lonlat_to_m(lon, lat, origin)
            (x1, y1), (x2, y2), (x3, y3) = metric_face
            denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
            if abs(denominator) < 1e-12:
                return sum(float(p["elev"]) for p in face_points) / 3.0 - min_elev
            a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / denominator
            b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / denominator
            c = 1.0 - a - b
            return sum(
                weight * (float(point["elev"]) - min_elev)
                for weight, point in zip((a, b, c), face_points)
            )

        def water_elevation(lon: float, lat: float) -> float:
            point = Point(lon, lat)
            containing = [
                (polygon, level)
                for polygon, level in flat_levels
                if polygon.covers(point)
            ]
            if containing:
                return containing[0][1] - min_elev
            if flat_levels:
                _polygon, level = min(
                    flat_levels, key=lambda item: item[0].distance(point)
                )
                return level - min_elev
            return elevation(lon, lat)

        for category, target in category_geometries.items():
            if target is None or target.is_empty:
                continue
            if category in category_pieces:
                tree, pieces, tiles = category_pieces[category]
                clipped = [
                    source_polygon.intersection(
                        _near(pieces[int(i)], source_polygon, tiles, int(i), tile_size))
                    for i in tree.query(source_polygon)
                ]
                clipped = [piece for piece in clipped if not piece.is_empty]
                if not clipped:
                    continue
            else:
                # Prepared predicates first: most DEM triangles miss a
                # category or lie wholly inside it, and an overlay against
                # the whole category is the slow path.
                if not target.intersects(source_polygon):
                    continue
                if target.covers(source_polygon):
                    clipped = [source_polygon]
                else:
                    clipped = source_polygon.intersection(target)
                    if clipped.is_empty:
                        continue
                    clipped = [clipped]
            vertices, faces, indices = surfaces[category]
            region = (
                face_regions[face_index]
                if face_regions is not None
                and category in _SEGMENTED_FLAT_CATEGORIES
                else None
            )
            for triangle in (
                triangle for piece in clipped
                for triangle in _surface_triangles(piece)
            ):
                triangle_indices = []
                for lon, lat in list(triangle.exterior.coords)[:-1]:
                    key = (round(lon, 12), round(lat, 12), region)
                    index = _shared_index(indices, lon, lat, (region,))
                    if index is None:
                        index = len(vertices)
                        indices[key] = index
                        if category == "water_flat":
                            surface_elevation = water_elevation(lon, lat)
                            vertex_z = surface_elevation - depths[category]
                        elif category == "water_flow" and mouth_sea_m is not None:
                            vertex_z = river_elevation(
                                lon, lat,
                                elevation(lon, lat) - depths[category],
                            )
                        else:
                            vertex_z = elevation(lon, lat) - depths[category]
                            family = _RAISED_CATEGORY_FAMILY.get(category)
                            if (
                                family is not None
                                and surface_raise is not None
                                and surface_raise.raises(family)
                            ):
                                vertex_z += surface_raise.raise_at(
                                    family, lon, lat
                                )
                        vertices.append([
                            *lonlat_to_m(lon, lat, origin),
                            vertex_z,
                        ])
                    triangle_indices.append(index)
                if len(set(triangle_indices)) == 3:
                    faces.append(triangle_indices)

    # The base must stay below even a one-metre water recess on flat terrain.
    surface_min = min(
        (
            vertex[2]
            for vertices, _faces, _indices in surfaces.values()
            for vertex in vertices
        ),
        default=0.0,
    )
    relief_floor = _base_floor(bbox, render_defaults, surface_min)
    if relief_floor_override is not None:
        relief_floor = min(relief_floor, float(relief_floor_override))
    # Flat-fixed solids each get one underside; the terrain floor then sits a
    # structural layer below the lowest of them so every hole stays closed.
    flat_solids: dict[str, list[dict]] = {}
    if surface_depth_mode == "flat_fixed":
        for category, (vertices, faces, _indices) in surfaces.items():
            if category == "terrain" or category in LANDCOVER_PARTS or not faces:
                continue
            flat_solids[category] = [
                {
                    "category": "water" if category.startswith("water_") else category,
                    "vertices": sorted(vertex_ids),
                    "top_min_m": min(vertices[i][2] for i in vertex_ids),
                    "top_max_m": max(vertices[i][2] for i in vertex_ids),
                    "underside_z_m": (
                        min(vertices[i][2] for i in vertex_ids)
                        - surface_depth_m - lower_by_m
                    ),
                }
                for vertex_ids in _connected_vertex_groups(faces)
            ]
        lowest_underside = min(
            (
                solid["underside_z_m"]
                for solids in flat_solids.values()
                for solid in solids
            ),
            default=None,
        )
        if lowest_underside is not None:
            relief_floor = min(
                relief_floor,
                lowest_underside
                - assembly_vertical_gap_m
                - _min_subsurface_m(render_defaults),
            )
    result: dict[str, trimesh.Trimesh] = {}
    water_solids: list[trimesh.Trimesh] = []
    water_undersides: list[dict] = []
    for category, (vertices, faces, _indices) in surfaces.items():
        if not faces:
            continue
        base_z = relief_floor
        if category in LANDCOVER_PARTS:
            # Always a thin layer under the ground, whatever the insert mode.
            base_z = [
                max(float(vertex[2]) - landcover_depth_m - lower_by_m, relief_floor)
                for vertex in vertices
            ]
        elif category != "terrain" and surface_depth_mode == "fixed":
            base_z = [
                max(
                    float(vertex[2]) - surface_depth_m - lower_by_m,
                    relief_floor,
                )
                for vertex in vertices
            ]
        elif category in flat_solids:
            base_z = [relief_floor] * len(vertices)
            for flat_solid in flat_solids[category]:
                for vertex_id in flat_solid["vertices"]:
                    base_z[vertex_id] = flat_solid["underside_z_m"]
        solid = _close_terrain_surface(
            vertices, faces, _surface_boundary_edges(faces), base_z
        )
        if face_regions is None or category not in _SEGMENTED_FLAT_CATEGORIES:
            # Pieces cut by rise keep their own copies of the shared wall
            # vertices: merged, the wall top would be used by four faces.
            solid.merge_vertices()
        solid.fix_normals()
        output_category = "water" if category.startswith("water_") else category
        solid.visual.face_colors = PART_COLORS[output_category]
        flat_report = [
            {key: value for key, value in flat_solid.items() if key != "vertices"}
            for flat_solid in flat_solids.get(category, [])
        ]
        if flat_report:
            solid.metadata["flat_undersides"] = flat_report
            if output_category == "water":
                water_undersides.extend(flat_report)
        if category == "terrain":
            result["terrain"] = solid
        elif output_category == "water" and preserve_water_categories:
            result[category] = solid
        elif output_category == "water":
            water_solids.append(solid)
        else:
            result[output_category] = solid
    if water_solids:
        result["water"] = trimesh.util.concatenate(water_solids)
        if water_undersides:
            result["water"].metadata["flat_undersides"] = water_undersides
    return result


def _surface_cut_volume(
    surface: trimesh.Trimesh,
    terrain_ceiling: float,
) -> trimesh.Trimesh | None:
    """Extend a recessed surface to a ceiling so it cuts its visible slot.

    Surface solids contain their top vertices first (see
    :func:`_close_terrain_surface`).  The printable insert stops at its own
    top, whereas the terrain subtraction must also remove material above that
    top; otherwise a recessed road or river would be buried by the original
    terrain skin.
    """
    vertex_count = len(surface.vertices)
    if vertex_count < 6 or vertex_count % 2:
        return None
    top_count = vertex_count // 2
    top_faces = [
        face.tolist()
        for face in surface.faces
        if all(int(index) < top_count for index in face)
    ]
    if not top_faces:
        return None
    ceiling = max(float(terrain_ceiling) + 0.01,
                  float(surface.vertices[:top_count, 2].max()))
    # The insert with its top lifted keeps the insert's own closed topology;
    # rebuilding it from the top faces can weld coincident top vertices whose
    # bottoms differ and open the walls between them.
    lifted = surface.vertices.copy()
    lifted[:top_count, 2] = ceiling
    cutter, _split = unpinch(
        trimesh.Trimesh(lifted, surface.faces.copy(), process=False))
    if cutter.is_watertight:
        cutter.fix_normals()
        return cutter
    top = surface.vertices[:top_count].copy()
    top[:, 2] = ceiling
    bottom = surface.vertices[top_count:, 2].tolist()
    cutter = _close_terrain_surface(
        top.tolist(), top_faces, _surface_boundary_edges(top_faces), bottom,
    )
    return _closed_cutter(cutter)


def _closed_cutter(cutter: trimesh.Trimesh) -> trimesh.Trimesh | None:
    """Weld a cutter closed from a surface, or ``None`` when it is no volume.

    An outline touching itself at a corner (a street grid, a sidewalk ring)
    gives the cutter a pinched edge; unpinched it is a volume again, where
    rejecting it left the terrain over the whole network.
    """
    cutter.merge_vertices()
    cutter, _split = unpinch(cutter)
    cutter.fix_normals()
    return cutter if cutter.is_watertight else None


def _surface_recess_volume(
    surface: trimesh.Trimesh,
    terrain_ceiling: float,
) -> trimesh.Trimesh | None:
    """Model only the void above a recessed surface.

    A single-solid model does not need a full-depth semantic insert.  Its
    visible road, water, or other recessed surface is simply the new top of
    the terrain after this shallow volume is removed.  Keeping the cutter's
    bottom on the requested surface avoids subtracting and then unioning the
    same volume with slightly different Boolean coordinates.
    """
    vertex_count = len(surface.vertices)
    if vertex_count < 6 or vertex_count % 2:
        return None
    top_count = vertex_count // 2
    top_faces = [
        face.tolist()
        for face in surface.faces
        if all(int(index) < top_count for index in face)
    ]
    if not top_faces:
        return None
    bottom = surface.vertices[:top_count].copy()
    top = bottom.copy()
    top[:, 2] = max(float(terrain_ceiling) + 0.01, float(top[:, 2].max()))
    cutter = _close_terrain_surface(
        top.tolist(), top_faces, _surface_boundary_edges(top_faces),
        bottom[:, 2].tolist(),
    )
    return _closed_cutter(cutter)


def _surface_footprint(surface: trimesh.Trimesh):
    """Return the plan outline of a top-first surface solid, or ``None``."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    count = len(surface.vertices)
    if count < 6 or count % 2:
        return None
    top_count = count // 2
    triangles = [
        Polygon(surface.vertices[face, :2])
        for face in surface.faces
        if all(int(index) < top_count for index in face)
    ]
    triangles = [triangle for triangle in triangles if triangle.area > 0]
    return unary_union(triangles) if triangles else None



def _near(piece, polygon, tiles: dict, key: int, tile_size: float):
    """``piece``, or for a piece much larger than a tile the part of it in
    the tile around ``polygon``: the same intersection with ``polygon``,
    without an overlay against all of ``piece`` for every DEM triangle."""
    if tile_size <= 0:
        return piece
    pminx, pminy, pmaxx, pmaxy = piece.bounds
    if max(pmaxx - pminx, pmaxy - pminy) < 4 * tile_size:
        return piece
    minx, miny, maxx, maxy = polygon.bounds
    margin = tile_size / 16.0 * 1.01
    column, row = int(minx // tile_size), int(miny // tile_size)
    west, south = column * tile_size - margin, row * tile_size - margin
    east, north = west + tile_size + 2 * margin, south + tile_size + 2 * margin
    if maxx > east or maxy > north:  # a long triangle: the whole piece
        return piece
    part = tiles.get((key, column, row))
    if part is None:
        from shapely.geometry import box

        part = piece.intersection(box(west, south, east, north))
        tiles[(key, column, row)] = part
    return part


def _resolve_assembly_gap(
    inserts: dict[str, trimesh.Trimesh],
    gap_m: float,
    minimum_wall_m: float,
) -> tuple[float, bool]:
    """Halve the gap until holes cannot swallow a printable terrain strip.

    Dilating the holes by ``gap_m`` removes any terrain between two inserts
    that are closer than twice the gap.  Strips thinner than the minimum wall
    cannot be printed anyway; a thicker one makes the gap shrink instead.
    """
    from shapely.ops import unary_union

    footprints = [
        footprint
        for part in inserts.values()
        for component in split_mesh(part)
        if (footprint := _surface_footprint(component)) is not None
    ]
    if not footprints or gap_m <= 0:
        return gap_m, False
    return _resolve_gap_for_plan(unary_union(footprints), gap_m, minimum_wall_m)


def _resolve_gap_for_plan(
    plan, gap_m: float, minimum_wall_m: float,
) -> tuple[float, bool]:
    """Halve ``gap_m`` until offsetting the metric ``plan`` keeps its strips."""
    applied = gap_m
    for _ in range(6):
        swallowed = plan.buffer(applied).buffer(-applied).difference(plan)
        threshold = max(minimum_wall_m / 2.0, 0.25 * applied)
        if swallowed.is_empty or swallowed.buffer(-threshold).is_empty:
            return applied, applied < gap_m
        applied /= 2.0
    return applied, True


def _apply_surface_depressions(
    dem_points: list[dict[str, float]], osm_features: Scene
) -> list[dict[str, float]]:
    """Lower DEM samples covered by water or close to mapped roads."""
    features = osm_features.features
    from shapely.geometry import Point, shape

    water = []
    roads = []
    for feature in features:
        tags = feature.tags
        geometry = feature.geometry
        if not geometry:
            continue
        try:
            geom = shape(geometry)
        except Exception as exc:
            record("surfaces", exc, feature, outcome=FALLBACK)
            continue
        if _is_surface_water(tags):
            water.append(geom)
        elif tags.get("highway") and _road_vertical_kind(tags) == "surface":
            roads.append(_road_surface_geometry(geom, tags))

    if not water and not roads:
        return dem_points

    adjusted = []
    for point in dem_points:
        xy = Point(point["lon"], point["lat"])
        depression = 0.0
        if any(area.covers(xy) for area in water):
            depression = 1.0
        elif any(corridor.covers(xy) for corridor in roads):
            depression = 0.5
        adjusted.append({**point, "elev": point["elev"] - depression})
    return adjusted


def _feature_surface_mesh(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    depth: float,
) -> trimesh.Trimesh | None:
    """Build a recessed printable surface for a water polygon or road line."""
    geometry = _feature_geometry(feature)
    tags = _feature_tags(feature)
    try:
        from shapely.geometry import LineString, Point, box, shape
        from shapely.ops import triangulate
        geom = shape(geometry)
        if tags.get("highway") and isinstance(geom, LineString):
            geom = _road_surface_geometry(geom, tags)
        geom = geom.intersection(box(bbox.west, bbox.south, bbox.east, bbox.north))
        if geom.is_empty:
            return None
        triangles = [
            triangle for triangle in triangulate(geom)
            if geom.covers(triangle.representative_point())
        ]
    except Exception as exc:
        record("surfaces", exc, feature)
        return None

    if not triangles:
        return None
    origin = _origin(bbox)
    nearby = [
        point["elev"] for point in dem_points
        if geom.covers(Point(point["lon"], point["lat"]))
    ]
    base_z = (min(nearby) if nearby else min(p["elev"] for p in dem_points)) - min_elev - depth
    vertices = []
    faces = []
    for triangle in triangles:
        coords = list(triangle.exterior.coords)[:-1]
        if len(coords) != 3:
            continue
        start = len(vertices)
        vertices.extend([
            (*lonlat_to_m(lon, lat, origin), base_z)
            for lon, lat in coords
        ])
        faces.append([start, start + 1, start + 2])
    if not faces:
        return None
    surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    surface.merge_vertices()
    vertices = surface.vertices.tolist()
    faces = surface.faces.tolist()
    edge_counts = {}
    for face in faces:
        for first, second in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((first, second)))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    return _close_terrain_surface(
        vertices, faces, boundary_edges, base_z - 0.05
    )
