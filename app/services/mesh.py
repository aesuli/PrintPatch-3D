"""Model assembly: ``build_full_mesh`` runs the build stages on one patch.

The stages live here; the geometry they use lives in the modules imported below.

Coordinate system for the produced mesh:
    X = metres East from bbox centre
    Y = metres North from bbox centre
    Z = metres relative to the local minimum elevation; the terrain base is
        below that minimum by 1% of the patch's shortest side.
"""
from __future__ import annotations

import dataclasses
import logging

import trimesh

from . import progress
from .bridges import build_bridge_mesh, _lower_elevated_roads
from .buildings import building_solids, plan_buildings
from .dem import _add_patch_corners
from .features import (_barrier_enabled, _base_floor, _bridge_family,
                       feature_decision_report, _is_active_travel,
                       _is_bridge_structure, _is_bridge_support, _is_crossing,
                       _is_railway_feature, _is_surface_parking, _is_surface_water,
                       _is_wall_barrier, _is_water_structure, _minimum_wall_mm,
                       _rail_platform_is_underground, _railway_omission_reason,
                       _railway_width_m, _road_vertical_kind, _road_width_m,
                       _sidewalk_tag_sides, _wall_footprint_geometry,
                       _water_structure_footprint_geometry)
from .geo import BBoxMetrics, _expand_outline, _geometry_to_metric, _origin
from .parts import PART_COLORS, count_components, split_mesh
from .portals import empty_portal_report
from .scene import barrier_type, build_vertical_relation_graph, Scene
from .solids import (_discard_boolean_slivers, _drop_zero_volume_scraps,
                     _single_solid_validation, SingleSolidError)
from .structures import build_wall_mesh, build_water_structure_mesh
from .surfaces import _resolve_gap_for_plan, _surface_zones
from .terrain import (_assign_intersections_by_class, _build_terrain_parts,
                      condition_dem, _cut_building_gap_holes,
                      _subtract_ground_cutters)
from .transport import (build_rail_platform_mesh, build_surface_rail_indication_meshes,
                        _railway_surface_geometry, _road_network_node_arms,
                        _road_network_node_degrees, _road_network_node_widths,
                        _road_surface_geometry, _taper_outline_exits,
                        _transport_end_degrees)
from .water import _flat_water_components, _sea_datum_m
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _Build:
    """The inputs, choices and growing results the build stages share."""

    bbox: BBoxMetrics
    scale: float
    include_terrain: bool
    include_buildings: bool
    include_roads: bool
    include_water: bool
    include_sea: bool
    include_rivers: bool
    include_lakes: bool
    include_railways: bool
    include_walls: bool
    include_structures: bool
    surface_depth_mode: str
    surface_depth_m: float
    render_defaults: MeshSettings | None
    surface_dem: list[dict[str, float]]
    scene: Scene
    assembly_mode: str = ""
    single_solid: bool = False
    horizontal_assembly_gap_mm: float = 0.0
    vertical_assembly_gap_mm: float = 0.0
    parts: list[trimesh.Trimesh] = dataclasses.field(default_factory=list)
    stats: dict = dataclasses.field(default_factory=dict)
    decisions: dict = dataclasses.field(default_factory=dict)
    elevated_report: dict | None = None
    input_scene_features: tuple = ()
    input_features: tuple = ()
    render_scene: Scene | None = None
    building_plan: object = None
    model_relief_floor: float = 0.0
    water_levels: list = dataclasses.field(default_factory=list)
    water_support: object = None
    zones: dict = dataclasses.field(default_factory=dict)
    transport_profile: object = None


def build_full_mesh(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    osm_features: Scene,
    scale: float = 1.0,
    include_terrain: bool = True,
    include_buildings: bool = True,
    include_roads: bool = True,
    include_water: bool = True,
    include_sea: bool = True,
    include_rivers: bool = True,
    include_lakes: bool = True,
    include_railways: bool = True,
    include_walls: bool = True,
    include_structures: bool = True,
    surface_depth_mode: str = "fixed",
    surface_depth_m: float = 5.0,
    render_defaults: MeshSettings | None = None,
) -> tuple[trimesh.Trimesh, dict]:
    """Build the model mesh of a patch, and the statistics of what it holds.

    The stages below run in order on one shared ``_Build``; each adds parts
    and fills its own statistics.
    """
    surface_dem = _add_patch_corners(bbox, dem_points)
    b = _Build(
        bbox=bbox, scale=scale,
        include_terrain=include_terrain, include_buildings=include_buildings,
        include_roads=include_roads, include_water=include_water,
        include_sea=include_sea, include_rivers=include_rivers,
        include_lakes=include_lakes, include_railways=include_railways,
        include_walls=include_walls, include_structures=include_structures,
        surface_depth_mode=surface_depth_mode, surface_depth_m=surface_depth_m,
        render_defaults=render_defaults, surface_dem=surface_dem,
        scene=osm_features,
    )
    choices = render_defaults or NEUTRAL_SETTINGS
    b.assembly_mode = assembly_mode = choices.assembly_mode
    b.single_solid = single_solid = assembly_mode == "single_watertight_solid"
    b.horizontal_assembly_gap_mm = float(choices.assembly_horizontal_gap_mm)
    b.vertical_assembly_gap_mm = float(choices.assembly_vertical_gap_mm)
    b.stats = _new_stats(surface_depth_mode, single_solid)
    _prepare_scene(b)
    _count_source_features(b)
    _profile_transport(b)
    _add_terrain(b)
    _add_bridges(b)
    _add_portals(b)
    _add_buildings(b)
    _add_rail_details(b)
    _add_walls(b)
    _add_water_structures(b)
    _record_disabled_families(b)
    return _assemble(b)


def _new_stats(surface_depth_mode: str, single_solid: bool) -> dict:
    """The statistics every model reports, before any stage has run."""
    return {
        "terrain_triangles": 0,
        "flat_fixed_applied": (
            surface_depth_mode == "flat_fixed" and not single_solid
        ),
        "flat_solid_undersides": [],
        "assembly_gap": {
            "requested_horizontal_m": 0.0, "applied_horizontal_m": 0.0,
            "requested_vertical_m": 0.0, "applied_vertical_m": 0.0,
            "requested_horizontal_mm": 0.0, "applied_horizontal_mm": 0.0,
            "requested_vertical_mm": 0.0, "applied_vertical_mm": 0.0,
            "requested_m": 0.0, "applied_m": 0.0,
            "requested_mm": 0.0, "applied_mm": 0.0,
        },
        "building_meshes": 0,
        "building_foundation_meshes": 0,
        "road_meshes": 0,
        "sidewalk_meshes": 0,
        "water_meshes": 0,
        "railway_meshes": 0,
        "rail_platform_meshes": 0,
        "rail_indication_meshes": 0,
        "embedded_tram_sections": 0,
        "wall_meshes": 0,
        "water_structure_meshes": 0,
        "bridge_meshes": 0,
        "bridge_structure_meshes": 0,
        "bridge_abutment_meshes": 0,
        "bridge_support_meshes": 0,
        "road_bridge_meshes": 0,
        "railway_bridge_meshes": 0,
        "transport_profile": {},
        "tunnel_portal_meshes": 0,
        "road_tunnel_portal_meshes": 0,
        "railway_tunnel_portal_meshes": 0,
        "culvert_portal_meshes": 0,
        "tunnel_portals": empty_portal_report(),
        "bridge_clearance_constraints": 0,
        "bridge_clearance_sources": {},
        "bridge_clearance_validation": {
            "checks": 0, "violations": 0, "minimum_achieved_m": None,
        },
        "buildings_with_height_tag": 0,
        "buildings_with_legacy_height_tag": 0,
        "skipped": 0,
        "total_triangles": 0,
    }


def _prepare_scene(b: _Build) -> None:
    """Lower elevated roads, condition the DEM, and resolve surface zones."""
    (
        bbox, include_buildings, include_roads, include_water, include_sea,
        include_rivers, include_lakes, include_structures, render_defaults,
        stats, surface_dem, scene,
    ) = (
        b.bbox, b.include_buildings, b.include_roads, b.include_water,
        b.include_sea, b.include_rivers, b.include_lakes, b.include_structures,
        b.render_defaults, b.stats, b.surface_dem, b.scene,
    )
    elevated_report = None
    if (
        include_roads and surface_dem
        and (render_defaults or NEUTRAL_SETTINGS).bridge_below == "ground"
    ):
        scene, elevated_report = _lower_elevated_roads(
            scene, bbox, surface_dem, render_defaults,
        )
    input_scene_features = scene.features
    input_features = tuple(feature for feature in scene.features if feature.is_renderable)
    render_scene = Scene(
        features=input_features,
        vertical_relations=build_vertical_relation_graph(input_features),
        source_metadata=dict(scene.source_metadata),
    )
    surface_dem, conditioning, building_plan, conditioned_defaults = condition_dem(
        bbox, surface_dem, scene, render_defaults, water_scene=render_scene,
        include_buildings=include_buildings, include_water=include_water,
        include_sea=include_sea, include_lakes=include_lakes,
        include_rivers=include_rivers,
    )
    stats.update(conditioning)
    if include_water:
        render_defaults = conditioned_defaults
    model_relief_floor = _base_floor(bbox, render_defaults)
    water_levels = []
    water_support = None
    zones = {}
    try:
        from shapely.ops import unary_union

        zones = _surface_zones(
            bbox,
            render_scene,
            include_water=include_water,
            include_sea=include_sea,
            include_rivers=include_rivers,
            include_lakes=include_lakes,
            include_structures=include_structures,
            render_defaults=render_defaults,
        )
        water_support = zones.get("water_support")
        # Strips closed between widened features of one family (real m²).
        stats["generalisation_merged_m2"] = {
            family: round(area, 3) for family, area in zones.get("merged_m2", {}).items()
        }
        embedded_tram = zones.get("embedded_tram")
        if embedded_tram is not None and not embedded_tram.is_empty:
            stats["embedded_tram_sections"] = len(
                getattr(embedded_tram, "geoms", [embedded_tram])
            )
        flat_water_parts = [
            geometry for geometry in (
                zones.get("still_water_support"), zones.get("sea_support")
            )
            if geometry is not None and not geometry.is_empty
        ]
        flat_water = unary_union(flat_water_parts) if flat_water_parts else None
        water_levels = _flat_water_components(
            flat_water, surface_dem, zones.get("sea_support"),
            _sea_datum_m(render_defaults),
        )
    except Exception as exc:
        record("water", exc, outcome=FALLBACK)
        water_levels = []
    (
        b.render_defaults, b.surface_dem, b.scene, b.elevated_report,
        b.input_scene_features, b.input_features, b.render_scene,
        b.building_plan, b.model_relief_floor, b.water_levels, b.water_support,
        b.zones,
    ) = (
        render_defaults, surface_dem, scene, elevated_report,
        input_scene_features, input_features, render_scene, building_plan,
        model_relief_floor, water_levels, water_support, zones,
    )


def _count_source_features(b: _Build) -> None:
    """Count source features and record what the model omits, and why."""
    (
        include_roads, include_sea, include_rivers, include_lakes,
        include_railways, include_structures, render_defaults,
        input_scene_features, input_features, render_scene,
    ) = (
        b.include_roads, b.include_sea, b.include_rivers, b.include_lakes,
        b.include_railways, b.include_structures, b.render_defaults,
        b.input_scene_features, b.input_features, b.render_scene,
    )
    decisions = {
        "input_features": len(input_features),
        "source_buildings": 0,
        "source_building_parts": 0,
        "source_roads": 0,
        "source_sidewalks": 0,
        "source_steps": 0,
        "inferred_sidewalk_bands": 0,
        "omitted_sidewalk_bands": 0,
        "source_water": 0,
        "source_railways": 0,
        "source_rail_platforms": 0,
        "source_bridge_roads": 0,
        "source_bridge_railways": 0,
        "source_bridge_structures": 0,
        "source_bridge_supports": 0,
        "source_tunnel_roads": 0,
        "source_tunnel_railways": 0,
        "source_vertical_conflicts": 0,
        "source_fords": 0,
        "source_culverts": 0,
        "source_walls": 0,
        "source_water_structures": 0,
        "rendered_buildings": 0,
        "multipart_building_groups": 0,
        "rendered_bridges": 0,
        "rendered_bridge_abutments": 0,
        "rendered_bridge_supports": 0,
        "rendered_tunnel_portals": 0,
        "rendered_culvert_portals": 0,
        "rendered_rail_platforms": 0,
        "rendered_rail_indications": 0,
        "rendered_sidewalks": 0,
        "rendered_walls": 0,
        "rendered_water_structures": 0,
        "omitted": {},
        "per_feature": [
            feature_decision_report(
                feature, render_defaults,
                include_sea=include_sea, include_rivers=include_rivers,
                include_lakes=include_lakes, include_structures=include_structures,
            )
            for feature in input_scene_features
        ],
    }
    decisions["source_fords"] = sum(
        relation.reason == "ford"
        for relation in render_scene.vertical_relations.relations
    )
    decisions["source_culverts"] = sum(
        relation.reason == "culvert"
        for relation in render_scene.vertical_relations.relations
    )
    for feature in input_scene_features:
        for decision in feature.decisions:
            if decision.status == "omitted" and decision.reason == "transport_category_disabled":
                decisions["omitted"][decision.reason] = (
                    decisions["omitted"].get(decision.reason, 0) + 1
                )
    for scene_feature in input_scene_features:
        tags = scene_feature.tags
        scene_type = scene_feature.rule.scene_type
        family = scene_feature.rule.family
        if family == "road" and _is_crossing(tags):
            decisions["omitted"]["crossing"] = (
                decisions["omitted"].get("crossing", 0) + 1
            )
            continue
        if scene_type == "Building":
            decisions["source_buildings"] += 1
        if scene_type == "BuildingPart":
            decisions["source_building_parts"] += 1
        if scene_type == "BridgeStructure":
            decisions["source_bridge_structures"] += 1
        if scene_type == "BridgeSupport":
            decisions["source_bridge_supports"] += 1
        if scene_type == "Barrier":
            decisions["source_walls"] += 1
        if _is_water_structure(tags):
            decisions["source_water_structures"] += 1
        if family == "road" and (
            tags.get("highway") or _is_surface_parking(tags)
        ):
            if _is_active_travel(tags):
                decisions["source_sidewalks"] += 1
            else:
                decisions["source_roads"] += 1
        if tags.get("highway") == "steps":
            decisions["source_steps"] += 1
            if (render_defaults or NEUTRAL_SETTINGS).steps == "omit":
                decisions["omitted"]["steps_policy_omit"] = (
                    decisions["omitted"].get("steps_policy_omit", 0) + 1
                )
        if tags.get("highway") and not _is_active_travel(tags):
            mode = (render_defaults or NEUTRAL_SETTINGS).sidewalks
            left, right = _sidewalk_tag_sides(
                tags, infer_all=mode == "infer_all"
            )
            requested_bands = int(left) + int(right)
            if requested_bands:
                if mode in {"infer_tagged", "infer_all"} and include_roads:
                    decisions["inferred_sidewalk_bands"] += requested_bands
                else:
                    decisions["omitted_sidewalk_bands"] += requested_bands
                    decisions["omitted"]["sidewalk_inference_policy"] = (
                        decisions["omitted"].get("sidewalk_inference_policy", 0)
                        + requested_bands
                    )
        if tags.get("highway"):
            road_kind = _road_vertical_kind(tags)
            if road_kind == "bridge":
                decisions["source_bridge_roads"] += 1
            elif road_kind == "tunnel":
                decisions["source_tunnel_roads"] += 1
            elif road_kind == "conflict":
                decisions["source_vertical_conflicts"] += 1
                if include_roads:
                    decisions["omitted"]["road_vertical_conflict"] = (
                        decisions["omitted"].get(
                            "road_vertical_conflict", 0
                        ) + 1
                    )
        if family == "water" and (
            scene_type == "Coastline" or _is_surface_water(tags)
        ):
            decisions["source_water"] += 1
        if scene_type == "RailPlatform":
            decisions["source_rail_platforms"] += 1
            if include_railways and _rail_platform_is_underground(tags):
                decisions["omitted"]["rail_platform_underground"] = (
                    decisions["omitted"].get("rail_platform_underground", 0) + 1
                )
        elif family == "railway" and _is_railway_feature(tags):
            decisions["source_railways"] += 1
            reason = _railway_omission_reason(tags)
            if reason == "bridge":
                decisions["source_bridge_railways"] += 1
            elif reason == "tunnel":
                decisions["source_tunnel_railways"] += 1
            elif reason == "vertical_conflict":
                decisions["source_vertical_conflicts"] += 1
            if include_railways:
                if reason == "tunnel":
                    decisions["omitted"]["railway_tunnel"] = (
                        decisions["omitted"].get("railway_tunnel", 0) + 1
                    )
                elif reason not in (None, "bridge"):
                    key = f"railway_{reason}"
                    decisions["omitted"][key] = (
                        decisions["omitted"].get(key, 0) + 1
                    )
    unsupported_families = sum(
        1
        for scene_feature in input_scene_features
        if scene_feature.rule.family == "structure"
        and not _is_bridge_structure(
            scene_feature.tags
        )
        and not _is_bridge_support(scene_feature.tags)
        and not _is_wall_barrier(
            scene_feature.tags
        )
        and not _is_water_structure(
            scene_feature.tags
        )
    )
    if unsupported_families:
        decisions["omitted"]["unsupported_family"] = unsupported_families
    b.decisions = decisions


def _profile_transport(b: _Build) -> None:
    """Solve road and railway profiles, and report road junctions."""
    (
        bbox, include_roads, include_railways, render_defaults, stats,
        surface_dem, scene, input_features,
    ) = (
        b.bbox, b.include_roads, b.include_railways, b.render_defaults, b.stats,
        b.surface_dem, b.scene, b.input_features,
    )
    transport_profile = None
    if surface_dem and (include_roads or include_railways):
        from .transport_profile import build_transport_profile

        transport_profile = build_transport_profile(
            input_features, bbox, surface_dem, render_defaults,
            families=tuple(
                family for family, included in (
                    ("road", include_roads), ("railway", include_railways),
                ) if included
            ),
        )
        stats["transport_profile"] = transport_profile.stats
    if include_roads:
        from shapely.geometry import Point as _Point, box as _box

        patch_box = _box(bbox.west, bbox.south, bbox.east, bbox.north)
        stats["road_junctions"] = {
            "junctions": sum(
                degree >= 3 and patch_box.covers(_Point(*key))
                for key, degree in _road_network_node_degrees(scene).items()
            ),
            "corner_radius_m": float(
                (render_defaults or NEUTRAL_SETTINGS).junction_corner_radius_m
            ),
        }
    b.transport_profile = transport_profile


def _add_terrain(b: _Build) -> None:
    """Add terrain and the flat surfaces (roads, water, railways) it carries."""
    (
        bbox, scale, include_terrain, include_roads, include_water, include_sea,
        include_rivers, include_lakes, include_railways, include_structures,
        surface_depth_mode, surface_depth_m, render_defaults,
        horizontal_assembly_gap_mm, vertical_assembly_gap_mm, parts, stats,
        decisions, surface_dem, render_scene, model_relief_floor,
        transport_profile,
    ) = (
        b.bbox, b.scale, b.include_terrain, b.include_roads, b.include_water,
        b.include_sea, b.include_rivers, b.include_lakes, b.include_railways,
        b.include_structures, b.surface_depth_mode, b.surface_depth_m,
        b.render_defaults, b.horizontal_assembly_gap_mm,
        b.vertical_assembly_gap_mm, b.parts, b.stats, b.decisions,
        b.surface_dem, b.render_scene, b.model_relief_floor, b.transport_profile,
    )
    progress.stage("terrain")
    if surface_dem and (
        include_terrain or include_roads or include_water or include_railways
    ):
        terrain_parts = _build_terrain_parts(
            bbox,
            surface_dem,
            render_scene,
            integrate_recesses=include_terrain,
            include_roads=include_roads,
            include_water=include_water,
            include_sea=include_sea,
            include_rivers=include_rivers,
            include_lakes=include_lakes,
            include_railways=include_railways,
            include_structures=include_structures,
            surface_depth_mode=surface_depth_mode,
            surface_depth_m=surface_depth_m,
            render_defaults=render_defaults,
            assembly_horizontal_gap_m=horizontal_assembly_gap_mm / scale,
            assembly_vertical_gap_m=vertical_assembly_gap_mm / scale,
            minimum_wall_m=float(
                ((render_defaults or NEUTRAL_SETTINGS).minimum_wall_mm or 0.0)
            ) / scale,
            surface_raise=transport_profile,
        )
        if terrain_parts:
            model_relief_floor = min(
                model_relief_floor,
                min(
                    float(vertex[2])
                    for surface in terrain_parts.values()
                    for vertex in surface.vertices
                ),
            )
        for category, surface in terrain_parts.items():
            if category == "terrain" and not include_terrain:
                continue
            if category == "road" and not include_roads:
                continue
            if category == "sidewalk" and not include_roads:
                continue
            if category == "water" and not include_water:
                continue
            if category == "railway" and not include_railways:
                continue
            if category == "terrain" and "assembly_gap" in surface.metadata:
                report = surface.metadata["assembly_gap"]
                stats["assembly_gap"] = {
                    **report,
                    "requested_horizontal_mm": round(
                        report["requested_horizontal_m"] * scale, 6
                    ),
                    "applied_horizontal_mm": round(
                        report["applied_horizontal_m"] * scale, 6
                    ),
                    "requested_vertical_mm": round(
                        report["requested_vertical_m"] * scale, 6
                    ),
                    "applied_vertical_mm": round(
                        report["applied_vertical_m"] * scale, 6
                    ),
                    "requested_mm": round(report["requested_m"] * scale, 6),
                    "applied_mm": round(report["applied_m"] * scale, 6),
                }
            stats["flat_solid_undersides"].extend(
                surface.metadata.get("flat_undersides", [])
            )
            surface.apply_scale(scale)
            parts.append(surface)
            if category == "terrain":
                stats["terrain_triangles"] += len(surface.faces)
                for recessed_category, count in surface.metadata.get(
                    "integrated_recess_counts", {}
                ).items():
                    stats[f"{recessed_category}_meshes"] += count
            elif category == "road":
                stats["road_meshes"] = count_components(surface)
            elif category == "sidewalk":
                count = count_components(surface)
                stats["sidewalk_meshes"] = count
                decisions["rendered_sidewalks"] += count
            elif category == "water":
                stats["water_meshes"] = count_components(surface)
            elif category == "railway":
                stats["railway_meshes"] = len(
                    split_mesh(surface)
                )

    if stats["flat_fixed_applied"]:
        undersides = stats["flat_solid_undersides"]
        stats["flat_segments"] = {
            "rise_limit_mm": round(float(
                (render_defaults or NEUTRAL_SETTINGS).flat_segment_rise_m) * scale, 6),
            "pieces": len(undersides),
            "largest_rise_mm": round(max(
                (piece["top_max_m"] - piece["top_min_m"] for piece in undersides),
                default=0.0) * scale, 6),
        }
    b.model_relief_floor = model_relief_floor


def _add_bridges(b: _Build) -> None:
    """Add bridge decks and their supports, and cut terrain below them."""
    (
        bbox, scale, include_roads, include_railways, render_defaults, parts,
        stats, decisions, surface_dem, scene, elevated_report, input_features,
        zones, transport_profile,
    ) = (
        b.bbox, b.scale, b.include_roads, b.include_railways, b.render_defaults,
        b.parts, b.stats, b.decisions, b.surface_dem, b.scene,
        b.elevated_report, b.input_features, b.zones, b.transport_profile,
    )
    progress.stage("bridges")
    bridge_terrain_cutters: list[trimesh.Trimesh] = []
    if (include_roads or include_railways) and surface_dem:
        min_elev = min(float(point["elev"]) for point in surface_dem)
        road_node_widths = _road_network_node_widths(
            scene, render_defaults
        )
        road_node_degrees = _road_network_node_degrees(scene)
        road_node_arms = _road_network_node_arms(scene, render_defaults)
        # What stays open below a deck (water, railways) and what generated
        # piers keep off (also roads and sidewalks), with a margin.
        bridge_open_below = bridge_pier_obstacles = None
        try:
            from shapely.geometry import box as _patch_box
            from shapely.ops import unary_union as _union

            _patch = _patch_box(bbox.west, bbox.south, bbox.east, bbox.north)
            _open = [
                zones.get(key) for key in ("water_support", "railway")
                if zones.get(key) is not None and not zones.get(key).is_empty
            ]
            if _open:
                bridge_open_below = _expand_outline(
                    _union(_open), 1.0, _origin(bbox), _patch,
                )
            _avoid = _open + [
                zones.get(key) for key in ("road", "sidewalk")
                if zones.get(key) is not None and not zones.get(key).is_empty
            ]
            if _avoid:
                bridge_pier_obstacles = _expand_outline(
                    _union(_avoid), 0.5, _origin(bbox), _patch,
                )
        except Exception as exc:
            record("bridges", exc, outcome=FALLBACK)
            logger.exception("Unable to resolve what lies below bridges")
        bridge_structures = []
        structure_coverage: dict[int, list] = {}
        outline_exit_tapers = 0
        transport_degrees = _transport_end_degrees(input_features)
        try:
            from shapely.geometry import shape
            from shapely.ops import unary_union

            bridge_ways = [
                (index, feature, _bridge_family(
                    feature.tags
                ))
                for index, feature in enumerate(input_features)
            ]
            bridge_ways = [
                (index, feature, family)
                for index, feature, family in bridge_ways
                if family is not None
                and (family != "road" or include_roads)
                and (family != "railway" or include_railways)
            ]
            for structure in input_features:
                structure_tags = structure.tags
                if not _is_bridge_structure(structure_tags):
                    continue
                outline = shape(structure.geometry)
                if outline.is_empty or outline.geom_type not in (
                    "Polygon", "MultiPolygon"
                ):
                    continue
                carriers = []
                for index, feature, family in bridge_ways:
                    line = shape(feature.geometry)
                    overlap = line.intersection(outline)
                    if not overlap.is_empty and overlap.length > 0:
                        carriers.append((overlap.length, index, feature, family))
                if not carriers:
                    continue
                # One mapped outline represents one physical deck even when
                # several carriageways, tracks, or footways run across it.
                # The longest carried way supplies the longitudinal profile.
                carriers.sort(key=lambda item: (-item[0], item[1]))
                _length, _index, profile_feature, family = carriers[0]
                # Narrow the outline to the roads where they leave it, so
                # a wide deck does not end in a step onto a narrow road.
                outline, tapered = _taper_outline_exits(
                    outline,
                    [
                        (
                            shape(carrier.geometry),
                            _road_width_m(carrier.tags, render_defaults)
                            if carrier_family == "road"
                            else _railway_width_m(carrier.tags, render_defaults),
                        )
                        for _overlap, _index, carrier, carrier_family in carriers
                    ],
                    render_defaults,
                    continues=lambda point: transport_degrees.get(
                        (round(point.x, 10), round(point.y, 10)), 0
                    ) >= 2,
                )
                outline_exit_tapers += tapered
                for _overlap, index, _feature, _family in carriers:
                    structure_coverage.setdefault(index, []).append(outline)
                bridge_structures.append((
                    profile_feature,
                    family,
                    outline,
                    [
                        carrier
                        for _overlap, _index, carrier, _family in carriers
                    ],
                ))
        except Exception as exc:
            record("bridges", exc)
            bridge_structures = []
            structure_coverage = {}

        stats["bridge_outline_exit_tapers"] = outline_exit_tapers
        stats["below_bridges"] = {
            "mode": str((render_defaults or NEUTRAL_SETTINGS).bridge_below),
            "generated_piers": 0,
            "filled_decks": 0,
            **({
                key: value for key, value in elevated_report.items()
                if key != "mode"
            } if elevated_report else {}),
        }
        bridge_jobs = [
            (feature, family, outline, True, profiles)
            for feature, family, outline, profiles in bridge_structures
        ]
        for index, feature, family in bridge_ways:
            coverage = structure_coverage.get(index)
            if not coverage:
                bridge_jobs.append((feature, family, None, False, None))
                continue
            try:
                line = shape(feature.geometry)
                terminal_endpoints = {
                    tuple(round(float(value), 10) for value in coordinate[:2])
                    for coordinate in (line.coords[0], line.coords[-1])
                    if transport_profile is None
                    or not transport_profile.is_bridge_junction(
                        family, *coordinate[:2]
                    )
                }
                covered = unary_union(coverage)
                residual_line = line.difference(covered)
                # Wholly inside its mapped bridge outline: nothing left to add.
                if residual_line.is_empty:
                    continue
                residual_candidate = (
                    _road_surface_geometry(
                        residual_line, feature.tags, render_defaults,
                        flat_endpoint_coordinates=terminal_endpoints,
                        node_widths_m=road_node_widths,
                        node_degrees=road_node_degrees,
                        node_arms=road_node_arms,
                    )
                    if family == "road"
                    else _railway_surface_geometry(
                        residual_line, feature.tags, render_defaults,
                        flat_endpoint_coordinates=terminal_endpoints,
                    )
                )
                # Cut-boundary endpoints receive a round overlap, while true
                # terminal endpoints stay flat. Subtracting the mapped outline
                # afterward turns that overlap into an exact complementary
                # seam, without retaining lateral road-width fringes inside a
                # fully covered carried-way section.
                residual = residual_candidate.difference(covered)
            except Exception as exc:
                record("bridges", exc, feature)
                residual = None
            if residual is not None and not residual.is_empty:
                # Keep the full centreline for its solved longitudinal profile,
                # but triangulate only the portion not owned by mapped bridge
                # outlines. Partial outline overlap must not consume the rest
                # of a carried way.
                bridge_jobs.append((feature, family, residual, False, None))
        reported_clearances: set[str] = set()
        for feature, family, outline, is_structure, profiles in progress.items(
            bridge_jobs
        ):
            if (
                family is None
                or (family == "road" and not include_roads)
                or (family == "railway" and not include_railways)
            ):
                continue
            bridge = build_bridge_mesh(
                feature,
                bbox,
                surface_dem,
                min_elev,
                input_features,
                footprint_override=outline,
                render_defaults=render_defaults,
                profile=transport_profile,
                profile_features=profiles,
                road_node_widths=road_node_widths,
                road_node_degrees=road_node_degrees,
                road_node_arms=road_node_arms,
                open_below=bridge_open_below,
                pier_obstacles=bridge_pier_obstacles,
            )
            if bridge is None or bridge.is_empty:
                key = "invalid_bridge_geometry"
                decisions["omitted"][key] = (
                    decisions["omitted"].get(key, 0) + 1
                )
                continue
            for cutter in bridge.metadata.get("terrain_cutters", []):
                if isinstance(cutter, trimesh.Trimesh) and not cutter.is_empty:
                    cutter.apply_scale(scale)
                    bridge_terrain_cutters.append(cutter)
            bridge.apply_scale(scale)
            # One part per colour (deck, rails on it), so the assembly gives
            # a railway bridge, like a road one, the volume it overlaps.
            parts.extend(_split_by_colour(bridge))
            count = int(bridge.metadata.get("deck_count", 1))
            stats["bridge_meshes"] += count
            if is_structure:
                stats["bridge_structure_meshes"] += count
            stats[f"{family}_bridge_meshes"] += count
            decisions["rendered_bridges"] += count
            abutments = int(bridge.metadata.get("abutment_count", 0))
            stats["bridge_abutment_meshes"] += abutments
            decisions["rendered_bridge_abutments"] += abutments
            supports = int(bridge.metadata.get("mapped_support_count", 0))
            stats["bridge_support_meshes"] += supports
            elevated = stats["below_bridges"]
            elevated["generated_piers"] += int(
                bridge.metadata.get("generated_pier_count", 0)
            )
            elevated["filled_decks"] += int(bridge.metadata.get("fill_count", 0))
            decisions["rendered_bridge_supports"] += supports
            rail_indications = int(bridge.metadata.get(
                "bridge_rail_indication_count", 0
            ))
            stats["rail_indication_meshes"] += rail_indications
            decisions["rendered_rail_indications"] += rail_indications
            if feature.scene_id in reported_clearances:
                continue
            reported_clearances.add(feature.scene_id)
            for source in bridge.metadata.get("clearance_sources", []):
                stats["bridge_clearance_constraints"] += 1
                sources = stats["bridge_clearance_sources"]
                sources[source] = sources.get(source, 0) + 1
            validation = stats["bridge_clearance_validation"]
            for check in bridge.metadata.get("clearance_checks", []):
                validation["checks"] += 1
                if not check["valid"]:
                    validation["violations"] += 1
                achieved = float(check["achieved_m"])
                current = validation["minimum_achieved_m"]
                validation["minimum_achieved_m"] = (
                    achieved if current is None else min(current, achieved)
                )

    if bridge_terrain_cutters:
        parts, _bridge_cut_count = _subtract_ground_cutters(
            parts, bridge_terrain_cutters, ground_classes={"terrain"}
        )
    b.parts = parts


def _split_by_colour(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """The faces of ``mesh`` grouped by colour, one mesh per colour."""
    import numpy as np

    colours = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
    unique, inverse = np.unique(colours, axis=0, return_inverse=True)
    if len(unique) <= 1:
        return [mesh]
    pieces = []
    for index, colour in enumerate(unique):
        piece = mesh.submesh(
            [np.flatnonzero(inverse.ravel() == index)], append=True, repair=False
        )
        piece.visual.face_colors = colour
        piece.metadata.update(mesh.metadata)
        pieces.append(piece)
    return pieces


def _add_portals(b: _Build) -> None:
    """Add tunnel and culvert portals, merging their ground into the terrain."""
    (
        bbox, scale, include_buildings, include_roads, include_water,
        include_railways, render_defaults, parts, stats, decisions, surface_dem,
        input_features, building_plan, zones,
    ) = (
        b.bbox, b.scale, b.include_buildings, b.include_roads, b.include_water,
        b.include_railways, b.render_defaults, b.parts, b.stats, b.decisions,
        b.surface_dem, b.input_features, b.building_plan, b.zones,
    )
    if surface_dem and (include_roads or include_railways or include_water):
        from shapely.ops import unary_union as _portal_union

        from .portals import build_portals, find_mouths, merge_portal_ground

        portal_report = stats["tunnel_portals"]
        mouths = find_mouths(
            input_features, bbox, render_defaults or NEUTRAL_SETTINGS,
            include_roads=include_roads, include_railways=include_railways,
            include_water=include_water, report=portal_report,
        )
        drawn_surfaces = [
            zones.get(key) for key in ("road", "sidewalk", "railway", "water")
            if zones.get(key) is not None and not zones.get(key).is_empty
        ]
        portal_build = build_portals(
            mouths, bbox, surface_dem,
            min(float(point["elev"]) for point in surface_dem), scale,
            render_defaults or NEUTRAL_SETTINGS,
            buildings=(
                _portal_union([c.footprint for c in building_plan.complexes])
                if include_buildings and building_plan is not None
                and building_plan.complexes else None
            ),
            surfaces=_portal_union(drawn_surfaces) if drawn_surfaces else None,
            report=portal_report,
        )
        for headwall in portal_build.headwalls:
            parts.append(headwall)
            kind = headwall.metadata.get("kind")
            if kind == "culvert":
                stats["culvert_portal_meshes"] += 1
                decisions["rendered_culvert_portals"] += 1
            else:
                stats["tunnel_portal_meshes"] += 1
                stats[f"{headwall.metadata['family']}_tunnel_portal_meshes"] += 1
                decisions["rendered_tunnel_portals"] += 1
        parts, _ground_cuts = merge_portal_ground(
            parts, portal_build.backfills, portal_build.cutters,
        )
    b.parts = parts


def _add_buildings(b: _Build) -> None:
    """Add buildings, with assembly-gap holes cut around them in the terrain."""
    (
        bbox, scale, include_buildings, render_defaults, single_solid,
        horizontal_assembly_gap_mm, vertical_assembly_gap_mm, parts, stats,
        decisions, surface_dem, input_features, building_plan,
    ) = (
        b.bbox, b.scale, b.include_buildings, b.render_defaults, b.single_solid,
        b.horizontal_assembly_gap_mm, b.vertical_assembly_gap_mm, b.parts,
        b.stats, b.decisions, b.surface_dem, b.input_features, b.building_plan,
    )
    progress.stage("buildings")
    if include_buildings:
        if building_plan is None:
            building_plan = plan_buildings(
                bbox, surface_dem, input_features, render_defaults
            )
        building_meshes, building_hole_jobs, building_report = building_solids(
            bbox, surface_dem, building_plan, input_features, render_defaults,
            scale,
        )
        building_report.update({
            key: value for key, value in building_plan.stats.items()
            if key not in building_report
        })
        stats["buildings"] = building_report
        stats["building_meshes"] = len(building_meshes)
        stats["buildings_with_height_tag"] = (
            building_report["height_sources"].get("height", 0)
        )
        stats["buildings_with_legacy_height_tag"] = (
            building_report["height_sources"].get("building:height_legacy", 0)
        )
        stats["building_foundation_meshes"] = building_report["foundations"]
        decisions["rendered_buildings"] = building_report["volumes"]
        decisions["multipart_building_groups"] = building_plan.stats.get(
            "multipart_complexes", 0
        )
        if building_report["outlines_replaced_by_parts"]:
            decisions["omitted"]["building_outline_replaced_by_parts"] = (
                building_report["outlines_replaced_by_parts"]
            )
        if building_plan.stats.get("underground_buildings"):
            decisions["omitted"]["building_underground"] = (
                building_plan.stats["underground_buildings"]
            )
        if building_report["outline_remainders"]:
            decisions.setdefault("repaired", {})[
                "building_outline_uncovered_remainder"
            ] = building_report["outline_remainders"]
        building_horizontal_gap_m = 0.0
        building_vertical_gap_m = 0.0
        if not single_solid and building_hole_jobs:
            building_horizontal_gap_m = horizontal_assembly_gap_mm / scale
            building_vertical_gap_m = vertical_assembly_gap_mm / scale
            report = stats.get("assembly_gap")
            if (
                report
                and report.get("reduced_to_preserve_terrain", False)
                and report["applied_horizontal_m"] > 0
            ):
                building_horizontal_gap_m = min(
                    building_horizontal_gap_m,
                    report["applied_horizontal_m"],
                )
        if building_horizontal_gap_m > 0 or building_vertical_gap_m > 0:
            import numpy as np
        terrain_index = next(
            (
                index for index, part in enumerate(parts)
                if len(part.faces) and bool((
                    np.asarray(part.visual.face_colors)
                    == PART_COLORS["terrain"]
                ).all())
            ),
            None,
        ) if building_horizontal_gap_m > 0 or building_vertical_gap_m > 0 else None
        if terrain_index is not None:
            import shapely
            from shapely.ops import unary_union

            building_origin = _origin(bbox)
            plan = unary_union([
                _geometry_to_metric(support, building_origin)
                for support, _bottom in building_hole_jobs
            ])
            building_horizontal_gap_m, _reduced = _resolve_gap_for_plan(
                plan, building_horizontal_gap_m,
                _minimum_wall_mm(render_defaults, 0.8)
                / scale,
            )
            parts[terrain_index], cut_count, failed_count = (
                _cut_building_gap_holes(
                    parts[terrain_index],
                    building_hole_jobs,
                    bbox,
                    building_horizontal_gap_m,
                    building_vertical_gap_m,
                    scale,
                    _minimum_wall_mm(render_defaults, 0.8),
                )
            )
            report = stats["assembly_gap"]
            report["building_holes_with_gap"] = cut_count
            report["building_holes_without_gap"] = failed_count
            report["reduced_to_preserve_terrain"] = bool(
                report.get("reduced_to_preserve_terrain", False) or _reduced
            )
            if cut_count:
                report["applied_horizontal_m"] = max(
                    float(report.get("applied_horizontal_m", 0.0)),
                    building_horizontal_gap_m,
                )
                report["applied_vertical_m"] = max(
                    float(report.get("applied_vertical_m", 0.0)),
                    building_vertical_gap_m,
                )
                report["applied_horizontal_mm"] = round(
                    float(report["applied_horizontal_m"]) * scale, 6
                )
                report["applied_vertical_mm"] = round(
                    float(report["applied_vertical_m"]) * scale, 6
                )
                report["applied_m"] = report["applied_horizontal_m"]
                report["applied_mm"] = report["applied_horizontal_mm"]
        parts.extend(building_meshes)
    elif decisions["source_buildings"] or decisions["source_building_parts"]:
        decisions["omitted"]["buildings_disabled"] = (
            decisions["source_buildings"] + decisions["source_building_parts"]
        )
    b.building_plan = building_plan


def _add_rail_details(b: _Build) -> None:
    """Add rail platforms and rail indications on surface track."""
    (
        bbox, scale, include_railways, render_defaults, parts, stats, decisions,
        surface_dem, input_features, transport_profile,
    ) = (
        b.bbox, b.scale, b.include_railways, b.render_defaults, b.parts,
        b.stats, b.decisions, b.surface_dem, b.input_features,
        b.transport_profile,
    )
    progress.stage("details")
    if include_railways and decisions["source_rail_platforms"]:
        min_elev = min(p["elev"] for p in surface_dem) if surface_dem else 0.0
        for feature in input_features:
            if (feature.rule.scene_type != "RailPlatform"
                    or _rail_platform_is_underground(feature.tags)):
                continue
            platform = build_rail_platform_mesh(
                feature, bbox, surface_dem, min_elev, scale,
                render_defaults=render_defaults,
            )
            if platform is None or platform.is_empty:
                decisions["omitted"]["invalid_rail_platform_geometry"] = (
                    decisions["omitted"].get("invalid_rail_platform_geometry", 0) + 1
                )
                continue
            parts.append(platform)
            count = count_components(platform)
            stats["rail_platform_meshes"] += count
            decisions["rendered_rail_platforms"] += count

    if include_railways and surface_dem:
        min_elev = min(float(point["elev"]) for point in surface_dem)
        for feature in input_features:
            if (
                feature.rule.family != "railway"
                or feature.rule.scene_type == "RailPlatform"
            ):
                continue
            indications = build_surface_rail_indication_meshes(
                feature, bbox, surface_dem, min_elev, scale,
                render_defaults=render_defaults,
                profile=transport_profile,
            )
            parts.extend(indications)
            stats["rail_indication_meshes"] += len(indications)
            decisions["rendered_rail_indications"] += len(indications)


def _add_walls(b: _Build) -> None:
    """Add walls, fences and hedges."""
    (
        bbox, scale, include_walls, render_defaults, parts, stats, decisions,
        surface_dem, input_features,
    ) = (
        b.bbox, b.scale, b.include_walls, b.render_defaults, b.parts, b.stats,
        b.decisions, b.surface_dem, b.input_features,
    )
    if include_walls and decisions["source_walls"]:
        min_elev = min(p["elev"] for p in surface_dem) if surface_dem else 0.0
        from shapely.geometry import box, mapping, shape
        for f in input_features:
            tags = f.tags
            if f.rule.scene_type != "Barrier":
                continue
            if not _barrier_enabled(tags, render_defaults):
                kind = (barrier_type(tags) or "boundary")
                decisions["omitted"][f"{kind}_policy_off"] = (
                    decisions["omitted"].get(f"{kind}_policy_off", 0) + 1
                )
                continue
            geom = f.geometry
            if geom.get("type") not in ("LineString", "MultiLineString"):
                stats["skipped"] += 1
                continue
            try:
                # Generalise symbolic boundaries to the minimum printable
                # width in model units.  Physical walls retain their mapped
                # dimensions, while a profile can still set their defaults.
                barrier_defaults = render_defaults or NEUTRAL_SETTINGS
                if barrier_type(tags) in {"fence", "hedge"}:
                    minimum_m = _minimum_wall_mm(barrier_defaults, 0.8) / scale
                    key = f"{barrier_type(tags)}_width_m"
                    barrier_defaults = dataclasses.replace(barrier_defaults, **{key: max(
                        float(getattr(barrier_defaults, key)), minimum_m,
                    )})
                footprint = _wall_footprint_geometry(shape(geom), tags, barrier_defaults)
                clipped = footprint.intersection(
                    box(bbox.west, bbox.south, bbox.east, bbox.north)
                )
                polygons = (
                    list(clipped.geoms)
                    if clipped.geom_type == "MultiPolygon"
                    else [clipped]
                )
            except Exception as exc:
                record("walls", exc, f)
                polygons = []
            for polygon in polygons:
                if polygon.is_empty or polygon.geom_type != "Polygon":
                    continue
                clipped_feature = f.with_geometry(mapping(polygon))
                w = build_wall_mesh(
                    clipped_feature, bbox, surface_dem, min_elev, scale,
                    render_defaults=barrier_defaults,
                )
                if w is None or w.is_empty:
                    stats["skipped"] += 1
                    continue
                stats["wall_meshes"] += 1
                decisions["rendered_walls"] += 1
                parts.append(w)
    elif decisions["source_walls"]:
        decisions["omitted"]["walls_disabled"] = decisions["source_walls"]


def _add_water_structures(b: _Build) -> None:
    """Add weirs, dams, piers and other water structures."""
    (
        bbox, scale, include_structures, surface_depth_mode, surface_depth_m,
        render_defaults, parts, stats, decisions, surface_dem, input_features,
        model_relief_floor, water_levels, water_support,
    ) = (
        b.bbox, b.scale, b.include_structures, b.surface_depth_mode,
        b.surface_depth_m, b.render_defaults, b.parts, b.stats, b.decisions,
        b.surface_dem, b.input_features, b.model_relief_floor, b.water_levels,
        b.water_support,
    )
    if include_structures and decisions["source_water_structures"]:
        min_elev = min(p["elev"] for p in surface_dem) if surface_dem else 0.0
        from shapely.geometry import box, mapping, shape
        for f in input_features:
            tags = f.tags
            if not _is_water_structure(tags):
                continue
            geom = f.geometry
            if geom.get("type") not in (
                "LineString", "MultiLineString", "Polygon", "MultiPolygon"
            ):
                stats["skipped"] += 1
                continue
            try:
                footprint = _water_structure_footprint_geometry(
                    shape(geom), tags, render_defaults
                )
                clipped = footprint.intersection(
                    box(bbox.west, bbox.south, bbox.east, bbox.north)
                )
                polygons = (
                    list(clipped.geoms)
                    if clipped.geom_type == "MultiPolygon"
                    else [clipped]
                )
            except Exception as exc:
                record("structures", exc, f)
                polygons = []
            for polygon in polygons:
                if polygon.is_empty or polygon.geom_type != "Polygon":
                    continue
                clipped_feature = f.with_geometry(mapping(polygon))
                structure = build_water_structure_mesh(
                    clipped_feature,
                    bbox,
                    surface_dem,
                    min_elev,
                    model_relief_floor,
                    water_support,
                    water_levels,
                    scale,
                    surface_depth_mode=surface_depth_mode,
                    surface_depth_m=surface_depth_m,
                    render_defaults=render_defaults,
                )
                if structure is None or structure.is_empty:
                    stats["skipped"] += 1
                    continue
                stats["water_structure_meshes"] += 1
                decisions["rendered_water_structures"] += 1
                parts.append(structure)
    elif decisions["source_water_structures"]:
        decisions["omitted"]["structures_disabled"] = (
            decisions["source_water_structures"]
        )


def _record_disabled_families(b: _Build) -> None:
    """Record source features of families switched off for this model."""
    (
        include_roads, include_water, include_railways, stats, decisions,
    ) = (
        b.include_roads, b.include_water, b.include_railways, b.stats,
        b.decisions,
    )
    if not include_roads and decisions["source_roads"]:
        decisions["omitted"]["roads_disabled"] = decisions["source_roads"]
    elif decisions["source_tunnel_roads"]:
        decisions["omitted"]["road_tunnel"] = decisions["source_tunnel_roads"]
    if not include_water and decisions["source_water"]:
        decisions["omitted"]["water_disabled"] = decisions["source_water"]
    if not include_railways and (
        decisions["source_railways"] or decisions["source_rail_platforms"]
    ):
        decisions["omitted"]["railways_disabled"] = (
            decisions["source_railways"] + decisions["source_rail_platforms"]
        )
    if stats["skipped"]:
        decisions["omitted"]["invalid_building_geometry"] = stats["skipped"]
    stats["feature_decisions"] = decisions


def _assemble(b: _Build) -> tuple[trimesh.Trimesh, dict]:
    """Resolve overlaps between parts and join them into the model mesh."""
    (
        assembly_mode, single_solid, parts, stats,
    ) = (
        b.assembly_mode, b.single_solid, b.parts, b.stats,
    )
    progress.stage("assembly")
    collision_validation: dict = {}
    if single_solid:
        # Manifold union resolves overlaps between actual solids directly.
        # Pre-cutting every lower-priority solid and adding the same occupied
        # volume back recreates coincident interfaces and numeric artifacts.
        collision_validation["strategy"] = "direct_union"
    else:
        parts = _assign_intersections_by_class(parts, collision_validation)
    stats["semantic_collision_validation"] = collision_validation
    if not parts:
        return trimesh.Trimesh(), stats

    nonempty_parts = [p for p in parts if not p.is_empty]
    if assembly_mode == "single_watertight_solid":
        if len(nonempty_parts) == 1:
            combined = nonempty_parts[0].copy()
        else:
            try:
                combined = trimesh.boolean.union(
                    nonempty_parts, engine="manifold"
                )
            except Exception as exc:
                raise SingleSolidError(
                    "Boolean union failed; inspect disconnected or invalid source features.",
                    {
                        "failure_codes": ["boolean_union_failed"],
                        "error": str(exc),
                    },
                ) from exc
        # Boolean output can contain several closed bodies.  Orient every body
        # outward independently so a detached shell has a positive volume.
        # Unlike mesh cleanup, this does not remove or alter any faces.
        combined.fix_normals(multibody=True)
        combined, components, discarded_slivers = _discard_boolean_slivers(combined)
        if combined.is_empty:
            raise SingleSolidError(
                "Boolean union produced only zero-thickness artifacts.",
                {"failure_codes": ["boolean_slivers_only"]},
            )
        combined.fix_normals(multibody=True)
        validation, failures = _single_solid_validation(
            combined, components=components
        )
        validation["discarded_boolean_slivers"] = discarded_slivers
        if failures:
            validation["failure_codes"] = failures
            raise SingleSolidError(
                "single-solid output failed validation: " + ", ".join(failures),
                validation,
            )
    else:
        nonempty_parts, stats["zero_volume_scraps_dropped"] = _drop_zero_volume_scraps(nonempty_parts)
        combined = trimesh.util.concatenate(nonempty_parts)
        validation = {
            "watertight": None,
            "connected_components": count_components(combined),
            "non_manifold_edges": None,
        }
    stats["assembly_mode"] = assembly_mode
    stats["mesh_validation"] = validation
    stats["total_triangles"] = int(len(combined.faces))
    return combined, stats
    b.parts = parts
