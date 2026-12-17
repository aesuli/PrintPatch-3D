"""Bridge decks, abutments and piers, and lowering elevated roads to the ground."""
from __future__ import annotations

import logging
import math

import trimesh

from .dem import _triangulated_dem_interpolator
from .features import _bridge_family, _is_bridge_support
from .geo import BBoxMetrics, EARTH_RADIUS_M, lonlat_to_m, _origin
from .measurements import parse_osm_length
from .parts import _feature_geometry, _feature_tags, PART_COLORS
from .scene import SceneFeature
from .solids import (_append_profiled_triangles, _build_terrain_profiled_prism,
                     _close_profiled_surface, _grid_pieces)
from .surfaces import _surface_cut_volume
from .transport import (_rail_indication_footprints, _railway_surface_geometry,
                        _road_surface_geometry)
from .geometry_errors import record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

logger = logging.getLogger(__name__)


def build_bridge_mesh(
    feature: SceneFeature | dict,
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    min_elev: float,
    scene_features: (
        list[SceneFeature] | tuple[SceneFeature, ...] | list[dict] | None
    ) = None,
    footprint_override=None,
    render_defaults: MeshSettings | None = None,
    profile=None,
    profile_features: list[SceneFeature] | None = None,
    road_node_widths: dict[tuple[float, float], float] | None = None,
    road_node_degrees: dict[tuple[float, float], int] | None = None,
    road_node_arms: dict[tuple[float, float], list] | None = None,
    open_below=None,
    pier_obstacles=None,
) -> trimesh.Trimesh | None:
    """Build a road or railway bridge deck while leaving its underlay untouched.

    Below the deck, ``bridge_below`` decides: ``open`` stands it on
    generated piers every ``bridge_pier_spacing_m`` (moved off
    ``pier_obstacles``, lon/lat), ``solid_on_land`` fills a road bridge down
    to the ground except over ``open_below`` (water and railways, lon/lat),
    ``solid_everywhere`` fills every bridge down to the ground. A fill reaches
    below the deepest recessed surface, overlapping what passes below, so no
    gap is left under it.

    The deck top follows the network profile (``transport_profile``): ends
    meet the ways they join at one height, clearances are met over what
    passes below, ramps keep to the ramp grade. A mapped bridge-structure
    outline can override the buffered-way footprint, so several carried ways
    share one deck; each part of it follows the nearest carried way.
    """
    from .transport_profile import build_transport_profile

    tags = _feature_tags(feature)
    family = _bridge_family(tags)
    if family is None:
        return None
    if not dem_points:
        return None
    scene_features = list(scene_features or [])
    if profile is None:
        profile = build_transport_profile(
            scene_features, bbox, dem_points, render_defaults
        )
    scene_id = getattr(feature, "scene_id", None)
    if scene_id is None or not profile.has_way(scene_id):
        return None
    try:
        from shapely.geometry import LineString, MultiLineString, Point, box, shape

        source = shape(_feature_geometry(feature))
        clipped = source.intersection(
            box(bbox.west, bbox.south, bbox.east, bbox.north)
        )
        lines = (
            [clipped]
            if isinstance(clipped, LineString)
            else list(clipped.geoms)
            if isinstance(clipped, MultiLineString)
            else []
        )
    except Exception as exc:
        record("bridges", exc, feature)
        return None

    origin = _origin(bbox)
    decks = []
    deck_count = 0
    abutment_count = 0
    bridge_rail_indication_count = 0
    mapped_support_count = 0
    terrain_cutters = []
    clearance_sources = []
    clearance_checks = []
    render_defaults = render_defaults or NEUTRAL_SETTINGS
    deck_thickness = float(render_defaults.bridge_deck_thickness_m)
    blend_length = float(render_defaults.road_height_transition_length_m)
    terrain_elevation = _triangulated_dem_interpolator(origin, dem_points)
    cell_m = float(profile.stats.get("sample_spacing_m", 4.0))

    carriers = [scene_id] + [
        item.scene_id for item in (profile_features or [])
        if getattr(item, "scene_id", None) not in (None, scene_id)
        and profile.has_way(item.scene_id)
    ]
    carrier_lines = []
    for carrier_id in carriers:
        carrier_feature = next(
            (item for item in scene_features
             if getattr(item, "scene_id", None) == carrier_id),
            feature if carrier_id == scene_id else None,
        )
        if carrier_feature is None:
            continue
        try:
            carrier_lines.append((carrier_id, shape(carrier_feature.geometry)))
        except Exception as exc:
            record("bridges", exc, carrier_feature)
            continue

    def top_on(carrier_id: str, lon: float, lat: float) -> float:
        """Profile top plus, near a way end, the road's cross slope."""
        top = profile.top_on_way(carrier_id, lon, lat)
        centre = profile.centre_on_way(carrier_id, lon, lat)
        if centre is not None and blend_length > 0:
            end_distance, centre_ground = centre
            blend = max(0.0, 1.0 - end_distance / blend_length)
            if blend > 0:
                top += blend * (terrain_elevation(lon, lat) - centre_ground)
        return top - min_elev

    def deck_elevation(lon: float, lat: float) -> float:
        if len(carrier_lines) <= 1:
            return top_on(scene_id, lon, lat)
        point = Point(lon, lat)
        carrier_id, _line = min(
            carrier_lines, key=lambda item: item[1].distance(point)
        )
        return top_on(carrier_id, lon, lat)

    below_mode = str(render_defaults.bridge_below)
    fill_everywhere = below_mode == "solid_everywhere"
    fill_below = fill_everywhere or (
        below_mode == "solid_on_land" and family == "road"
    )
    # Deeper than any surface is recessed (water, roads) and than a rail
    # bed is raised, so the fill meets whatever is left below it.
    fill_depth = deck_thickness + max(0.0, *(
        abs(float(getattr(render_defaults, name, 0.0) or 0.0))
        for name in (
            "road_recess_m", "railway_offset_m",
            "still_water_recess_m", "flowing_water_recess_m",
        )
    ))
    pier_spacing = float(render_defaults.bridge_pier_spacing_m)
    pier_thickness = max(
        float(render_defaults.bridge_pier_thickness_m),
        float(render_defaults.minimum_wall_m or 0.0),
    )
    generated_pier_count = 0
    fill_count = 0

    def under_deck(lon: float, lat: float) -> float:
        return deck_elevation(lon, lat) - deck_thickness + 0.02

    for anchor in profile.anchors:
        if anchor["node"] not in {
            node for part in profile._by_way.get(scene_id, [])
            for node in part.nodes
        }:
            continue
        clearance_sources.append(anchor["source"])
        clearance_checks.append({
            "source": anchor["source"],
            "required_m": float(anchor["required_m"]),
            "achieved_m": float(anchor["achieved_m"]),
            "valid": bool(anchor["achieved_m"] + 1e-6 >= anchor["required_m"]),
        })

    for line in lines:
        if line.is_empty or line.length <= 0:
            continue
        coordinates = list(line.coords)
        terminal_endpoints = {
            tuple(round(float(value), 10) for value in coordinate[:2])
            for coordinate in (coordinates[0], coordinates[-1])
            if not profile.is_bridge_junction(family, *coordinate[:2])
        }
        if footprint_override is not None:
            footprint = footprint_override
        elif family == "road":
            footprint = _road_surface_geometry(
                line, tags, render_defaults,
                flat_endpoint_coordinates=terminal_endpoints,
                node_widths_m=road_node_widths,
                node_degrees=road_node_degrees,
                node_arms=road_node_arms,
            )
        else:
            footprint = _railway_surface_geometry(
                line, tags, render_defaults,
                flat_endpoint_coordinates=terminal_endpoints,
            )
        footprint = footprint.intersection(
            box(bbox.west, bbox.south, bbox.east, bbox.north)
        )
        if footprint.is_empty:
            continue
        vertices: list[list[float]] = []
        faces: list[list[int]] = []
        indices: dict[tuple[float, float], int] = {}
        for piece in _grid_pieces(footprint, origin, cell_m):
            _append_profiled_triangles(
                piece, origin, deck_elevation, vertices, faces, indices,
            )
        if not faces:
            continue
        deck = _close_profiled_surface(
            vertices, faces, thickness=deck_thickness
        )
        terrain_cutter = _surface_cut_volume(
            deck,
            max(float(point["elev"]) for point in dem_points) - min_elev + 0.1,
        )
        if terrain_cutter is not None and not terrain_cutter.is_empty:
            terrain_cutters.append(terrain_cutter)
        deck.merge_vertices()
        deck.fix_normals()
        deck.visual.face_colors = PART_COLORS["bridge"]
        decks.append(deck)
        deck_count += 1

        if render_defaults.bridge_mapped_supports:
            for support_feature in scene_features or []:
                support_tags = _feature_tags(support_feature)
                if not _is_bridge_support(support_tags):
                    continue
                try:
                    support_geometry = shape(_feature_geometry(support_feature))
                    support_point = support_geometry.representative_point()
                except Exception as exc:
                    record("bridges", exc, support_feature)
                    continue
                if not footprint.covers(support_point):
                    continue
                support_top = (
                    deck_elevation(support_point.x, support_point.y)
                    - deck_thickness + 0.02
                )
                support_ground = terrain_elevation(
                    support_point.x, support_point.y
                ) - min_elev
                support_height = support_top - support_ground
                if support_height <= 0.05:
                    continue
                diameter = parse_osm_length(support_tags.get("diameter"))
                if diameter is None:
                    diameter = parse_osm_length(support_tags.get("width"))
                if diameter is None or not 0.1 <= diameter <= 20.0:
                    diameter = float(render_defaults.bridge_support_diameter_m)
                support = trimesh.creation.cylinder(
                    radius=diameter / 2.0,
                    height=support_height,
                    sections=16,
                )
                support_x, support_y = lonlat_to_m(
                    support_point.x, support_point.y, origin
                )
                support.apply_translation([
                    support_x,
                    support_y,
                    support_ground + support_height / 2.0,
                ])
                support.visual.face_colors = PART_COLORS["bridge"]
                support.metadata["semantic_class"] = "bridge_support"
                decks.append(support)
                mapped_support_count += 1

        if fill_below:
            fill_footprint = footprint
            if (
                not fill_everywhere
                and open_below is not None and not open_below.is_empty
            ):
                fill_footprint = footprint.difference(open_below)
            if not fill_footprint.is_empty and fill_footprint.area > 0:
                fill = _build_terrain_profiled_prism(
                    fill_footprint, bbox, dem_points, min_elev, 0.0,
                    PART_COLORS["bridge"], top_z_at=under_deck, cell_m=cell_m,
                    bottom_depth=fill_depth,
                )
                if fill is not None and not fill.is_empty:
                    fill.metadata["semantic_class"] = "bridge_fill"
                    decks.append(fill)
                    fill_count += 1
        elif pier_spacing > 0:
            generated_pier_count += _append_generated_piers(
                decks, line, footprint, bbox, dem_points, min_elev,
                origin, terrain_elevation, under_deck,
                spacing=pier_spacing, thickness=pier_thickness,
                obstacles=pier_obstacles,
                mapped=[
                    shape(_feature_geometry(item)).representative_point()
                    for item in scene_features or []
                    if _is_bridge_support(_feature_tags(item))
                ] if render_defaults.bridge_mapped_supports else [],
                minimum_height=max(1.0, 2.0 * deck_thickness),
                cell_m=cell_m,
            )

        if (
            family == "railway"
            and tags.get("railway") != "tram"
            and render_defaults.railway_rail_indications
        ):
            rail_relief = float(render_defaults.railway_rail_relief_m)
            for rail_footprint in _rail_indication_footprints(
                line, tags, render_defaults
            ):
                rail_footprint = rail_footprint.intersection(footprint)
                if rail_footprint.is_empty:
                    continue
                rail_vertices: list[list[float]] = []
                rail_faces: list[list[int]] = []
                rail_indices: dict[tuple[float, float], int] = {}
                _append_profiled_triangles(
                    rail_footprint,
                    origin,
                    lambda lon, lat: deck_elevation(lon, lat) + rail_relief,
                    rail_vertices,
                    rail_faces,
                    rail_indices,
                )
                if not rail_faces:
                    continue
                rail_mesh = _close_profiled_surface(
                    rail_vertices, rail_faces, thickness=rail_relief
                )
                rail_mesh.merge_vertices()
                rail_mesh.fix_normals()
                rail_mesh.visual.face_colors = PART_COLORS["railway"]
                rail_mesh.metadata["semantic_class"] = "bridge_rail_indication"
                decks.append(rail_mesh)
                bridge_rail_indication_count += 1

        if render_defaults.bridge_abutments and not fill_below:
            try:
                from shapely.geometry import LineString
                from shapely.ops import transform

                cosine = math.cos(math.radians(origin[1]))

                def to_local(x, y, z=None):
                    return (
                        math.radians(x - origin[0]) * EARTH_RADIUS_M * cosine,
                        math.radians(y - origin[1]) * EARTH_RADIUS_M,
                    )

                def to_geographic(x, y, z=None):
                    return (
                        origin[0] + math.degrees(x / (EARTH_RADIUS_M * cosine)),
                        origin[1] + math.degrees(y / EARTH_RADIUS_M),
                    )

                local_line = transform(to_local, line)
                local_footprint = transform(to_local, footprint)
                abutment_depth = float(render_defaults.bridge_abutment_depth_m)
                source_endpoints = {
                    tuple(coordinate[:2]) for coordinate in (
                        list(source.coords)[0], list(source.coords)[-1]
                    )
                } if source.geom_type == "LineString" else set()
                geographic_endpoints = [coordinates[0], coordinates[-1]]
                for endpoint_index, progress_m in (
                    (0, abutment_depth / 2.0),
                    (1, max(0.0, local_line.length - abutment_depth / 2.0)),
                ):
                    endpoint = geographic_endpoints[endpoint_index]
                    if tuple(endpoint[:2]) not in source_endpoints:
                        continue
                    centre = local_line.interpolate(progress_m)
                    nearby = local_line.interpolate(
                        min(local_line.length, progress_m + 0.05)
                        if endpoint_index == 0
                        else max(0.0, progress_m - 0.05)
                    )
                    dx, dy = nearby.x - centre.x, nearby.y - centre.y
                    tangent_length = math.hypot(dx, dy)
                    if tangent_length <= 0:
                        continue
                    nx, ny = -dy / tangent_length, dx / tangent_length
                    span = max(bbox.width_m, bbox.height_m) * 2.0
                    cross_line = LineString([
                        (centre.x - nx * span, centre.y - ny * span),
                        (centre.x + nx * span, centre.y + ny * span),
                    ])
                    local_slice = local_footprint.intersection(
                        cross_line.buffer(abutment_depth / 2.0, cap_style=2)
                    )
                    if local_slice.is_empty:
                        continue
                    anchor = line.interpolate(
                        progress_m / local_line.length, normalized=True
                    )
                    underside = (
                        deck_elevation(anchor.x, anchor.y) - deck_thickness
                    )
                    ground = terrain_elevation(anchor.x, anchor.y) - min_elev
                    if underside <= ground + 0.05:
                        continue
                    abutment = _build_terrain_profiled_prism(
                        transform(to_geographic, local_slice), bbox, dem_points,
                        min_elev, 0.0, PART_COLORS["bridge"],
                        flat_top_z=underside + 0.02,
                    )
                    if abutment is not None and not abutment.is_empty:
                        abutment.metadata["semantic_class"] = "bridge_abutment"
                        decks.append(abutment)
                        abutment_count += 1
            except Exception as exc:
                record("bridges", exc, feature)
                logger.exception("Unable to construct bridge abutments")
    if not decks:
        return None
    result = trimesh.util.concatenate(decks)
    result.metadata["clearance_sources"] = clearance_sources
    result.metadata["clearance_checks"] = clearance_checks
    result.metadata["deck_count"] = deck_count
    result.metadata["abutment_count"] = abutment_count
    result.metadata["bridge_rail_indication_count"] = (
        bridge_rail_indication_count
    )
    result.metadata["mapped_support_count"] = mapped_support_count
    result.metadata["generated_pier_count"] = generated_pier_count
    result.metadata["fill_count"] = fill_count
    result.metadata["terrain_cutters"] = terrain_cutters
    return result


def _lower_elevated_roads(scene, bbox, dem_points, render_defaults):
    """Draw road bridges at ground level, except over water or a railway.

    A road bridge way stays a bridge when the network profile finds water
    or a railway below it; every other one loses its bridge tag and becomes
    a ground road, so the remaining bridges ramp down onto it.
    """
    import dataclasses

    from .scene import Scene, build_vertical_relation_graph, semantic_rule
    from .transport_profile import build_transport_profile

    renderable = [feature for feature in scene.features if feature.is_renderable]
    profile = build_transport_profile(
        renderable, bbox, dem_points, render_defaults,
    )
    open_nodes = {
        anchor["node"] for anchor in profile.anchors
        if anchor["source"] in ("water", "railway")
    }
    kept = lowered = 0
    features = []
    for feature in scene.features:
        if _bridge_family(feature.tags) == "road":
            nodes = {
                node for part in profile._by_way.get(feature.scene_id, [])
                for node in part.nodes
            }
            if nodes & open_nodes:
                kept += 1
            else:
                tags = {
                    key: value for key, value in feature.tags.items()
                    if key not in ("bridge", "bridge:structure", "layer")
                }
                feature = dataclasses.replace(
                    feature, tags=tags, rule=semantic_rule(tags),
                )
                lowered += 1
        features.append(feature)
    features = tuple(features)
    lowered_scene = Scene(
        features=features,
        vertical_relations=build_vertical_relation_graph(features),
        source_metadata=dict(scene.source_metadata),
    )
    return lowered_scene, {
        "mode": "ground",
        "lowered_ways": lowered,
        "kept_over_water_or_railway": kept,
    }


def _append_generated_piers(
    decks: list, line, footprint, bbox, dem_points, min_elev, origin,
    terrain_elevation, under_deck, *, spacing: float, thickness: float,
    obstacles=None, mapped=(), minimum_height: float = 1.0,
    cell_m: float = 0.0,
) -> int:
    """Stand an open deck on blade piers across it, about every ``spacing``.

    Piers are evenly spread along the carried way, slid along it (up to a
    quarter of the spacing) off ``obstacles`` (roads, railways, water
    below), skipped where the deck is under ``minimum_height`` above the
    ground or a mapped support stands within half the spacing.
    """
    from shapely.geometry import LineString
    from shapely.ops import transform

    cosine = math.cos(math.radians(origin[1]))

    def to_local(x, y, z=None):
        return (
            math.radians(x - origin[0]) * EARTH_RADIUS_M * cosine,
            math.radians(y - origin[1]) * EARTH_RADIUS_M,
        )

    def to_geographic(x, y, z=None):
        return (
            origin[0] + math.degrees(x / (EARTH_RADIUS_M * cosine)),
            origin[1] + math.degrees(y / EARTH_RADIUS_M),
        )

    local_line = transform(to_local, line)
    length = local_line.length
    count = int(math.ceil(length / spacing))
    if count < 2:
        return 0
    local_footprint = transform(to_local, footprint)
    local_mapped = [transform(to_local, point) for point in mapped]
    span = max(bbox.width_m, bbox.height_m) * 2.0
    step = spacing / 8.0
    built = 0
    for k in range(1, count):
        nominal = length * k / count
        if any(
            abs(local_line.project(point) - nominal) < spacing / 2.0
            and local_line.distance(point) < 15.0
            for point in local_mapped
        ):
            continue
        for shift in (0, 1, -1, 2, -2):
            progress = nominal + shift * step
            if not thickness <= progress <= length - thickness:
                continue
            centre = local_line.interpolate(progress)
            ahead = local_line.interpolate(min(length, progress + 0.05))
            behind = local_line.interpolate(max(0.0, progress - 0.05))
            dx, dy = ahead.x - behind.x, ahead.y - behind.y
            norm = math.hypot(dx, dy)
            if norm <= 0:
                continue
            nx, ny = -dy / norm, dx / norm
            cross = LineString([
                (centre.x - nx * span, centre.y - ny * span),
                (centre.x + nx * span, centre.y + ny * span),
            ])
            local_slice = local_footprint.intersection(
                cross.buffer(thickness / 2.0, cap_style=2)
            )
            if local_slice.is_empty or local_slice.area <= 0:
                continue
            anchor = transform(to_geographic, centre)
            height = (
                under_deck(anchor.x, anchor.y)
                - (terrain_elevation(anchor.x, anchor.y) - min_elev)
            )
            if height < minimum_height:
                break
            pier_footprint = transform(to_geographic, local_slice)
            if obstacles is not None and pier_footprint.intersects(obstacles):
                continue
            pier = _build_terrain_profiled_prism(
                pier_footprint, bbox, dem_points, min_elev, 0.0,
                PART_COLORS["bridge"], top_z_at=under_deck, cell_m=cell_m,
            )
            if pier is not None and not pier.is_empty:
                pier.metadata["semantic_class"] = "bridge_pier"
                decks.append(pier)
                built += 1
            break
    return built
