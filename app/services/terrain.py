"""Terrain mesh and terrain parts with their recesses, DEM conditioning to water,
and resolution of collisions between parts.
"""
from __future__ import annotations

import dataclasses
import logging

import trimesh

from .geo import BBoxMetrics, _expand_outline, _origin
from .parts import (LANDCOVER_PARTS, PART_COLORS, _PRIORITY_SOLID_CLASSES, _SURFACE_SOLID_CLASSES,
                    count_components, split_mesh)
from .scene import Scene
from .solids import (_append_profiled_triangles, _close_terrain_surface,
                     _min_subsurface_m, _surface_boundary_edges, unpinch)
from .surfaces import (_build_surface_meshes, _RAISED_CATEGORY_FAMILY,
                       _resolve_assembly_gap, _surface_cut_volume,
                       _surface_recess_volume, _surface_zones)
from .water import (_condition_coastal_dem, _condition_lake_dem,
                    _flat_water_components, _sea_datum_m, _sea_reference_geometry)
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

logger = logging.getLogger(__name__)


def _assign_intersections_by_class(
    parts: list[trimesh.Trimesh],
    report: dict | None = None,
) -> list[trimesh.Trimesh]:
    """Give buildings, walls, structures, then bridges overlap ownership."""
    import numpy as np

    color_classes = {
        tuple(color): name for name, color in PART_COLORS.items()
    }
    if report is not None:
        report.update({
            "candidate_pairs": 0,
            "resolved_targets": 0,
            "unresolved_targets": 0,
        })

    def mesh_class(mesh: trimesh.Trimesh) -> str | None:
        colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
        if not len(colors):
            return None
        unique = np.unique(colors, axis=0)
        if len(unique) != 1:
            return None
        return color_classes.get(tuple(int(value) for value in unique[0]))

    def overlaps_bounds(first: trimesh.Trimesh, second: trimesh.Trimesh) -> bool:
        return bool(np.all(
            np.minimum(first.bounds[1], second.bounds[1])
            - np.maximum(first.bounds[0], second.bounds[0]) > 1e-9
        ))

    classed_parts = [
        (index, part, mesh_class(part)) for index, part in enumerate(parts)
    ]
    by_class = {
        name: [
            (index, part)
            for index, part, category in classed_parts
            if category == name
        ]
        for name in _PRIORITY_SOLID_CLASSES
    }
    resolved_priority: list[trimesh.Trimesh] = []
    resolved_by_index: dict[int, trimesh.Trimesh] = {}

    def subtract_higher_priority(
        part: trimesh.Trimesh,
        material_class: str,
        cutters: list[trimesh.Trimesh],
    ) -> trimesh.Trimesh:
        def boolean_volume(mesh: trimesh.Trimesh) -> trimesh.Trimesh | None:
            """Return an equivalent, positively oriented Boolean operand.

            Trimesh's manifold adapter requires ``is_volume`` rather than
            merely a closed-looking triangle soup.  Generated multi-body
            parts can carry inward winding on one body, so normalize every
            body before handing it to the backend.  A genuinely open or
            degenerate mesh cannot safely take part in a volume Boolean.
            """
            candidate, split = unpinch(mesh)
            candidate = candidate.copy() if candidate is mesh else candidate
            if split and report is not None:
                report["unpinched_edges"] = report.get("unpinched_edges", 0) + split
            candidate.fix_normals(multibody=True)
            return candidate if candidate.is_volume else None

        target = boolean_volume(part)
        if target is None:
            logger.warning(
                "Skipping overlap subtraction for non-volume %s mesh",
                material_class,
            )
            return part
        relevant = []
        for cutter in cutters:
            if not overlaps_bounds(target, cutter):
                continue
            normalized = boolean_volume(cutter)
            if normalized is not None:
                relevant.append(normalized)
            else:
                logger.warning(
                    "Ignoring non-volume overlap cutter for %s mesh",
                    material_class,
                )
        if not relevant:
            target.visual.face_colors = PART_COLORS[material_class]
            return target
        if report is not None:
            report["candidate_pairs"] += len(relevant)
        try:
            result = trimesh.boolean.difference(
                [target, *relevant], engine="manifold"
            )
        except Exception:
            if report is not None:
                report["unresolved_targets"] += 1
            raise
        if report is not None:
            target_volume = abs(float(target.volume))
            result_volume = (
                0.0 if result.is_empty
                else abs(float(result.volume)) if result.is_volume
                else target_volume
            )
            removed = target_volume - result_volume
            if removed > max(target_volume * 1e-9, 1e-9):
                report["resolved_targets"] += 1
            elif not result.is_empty and not result.is_volume:
                report["unresolved_targets"] += 1
        if not result.is_empty:
            result.visual.face_colors = PART_COLORS[material_class]
            # The difference can leave closed zero-volume scraps (faces back
            # to back where a cutter meets a face flush); trimesh divides by
            # their volume for a centre of mass it does not use. They are
            # not flipped, and _drop_zero_volume_scraps removes them later.
            with np.errstate(invalid="ignore", divide="ignore"):
                result.fix_normals()
        return result

    for material_class in _PRIORITY_SOLID_CLASSES:
        # Parts of one semantic class are peers, not cutters. In particular,
        # independently mapped bridge ways overlap at shared junctions; using
        # the first deck as a cutter for the next one deletes valid junction
        # material. Only classes resolved in earlier priority tiers own volume.
        higher_priority = list(resolved_priority)
        resolved_class = []
        for index, part in by_class[material_class]:
            resolved = subtract_higher_priority(
                part, material_class, higher_priority
            )
            resolved_by_index[index] = resolved
            if not resolved.is_empty:
                resolved_class.append(resolved)
        resolved_priority.extend(resolved_class)

    resolved_parts = []
    for index, part, material_class in classed_parts:
        if material_class in _PRIORITY_SOLID_CLASSES:
            resolved = resolved_by_index[index]
        elif material_class in _SURFACE_SOLID_CLASSES:
            resolved = subtract_higher_priority(
                part, material_class, resolved_priority
            )
        else:
            resolved = part
        if not resolved.is_empty:
            resolved_parts.append(resolved)
    return resolved_parts


def _subtract_ground_cutters(
    parts: list[trimesh.Trimesh],
    cutters: list[trimesh.Trimesh],
    ground_classes: set[str] | None = None,
) -> tuple[list[trimesh.Trimesh], int]:
    """Carve voids (such as below bridges) from ground-level semantic solids."""
    if not cutters:
        return parts, 0
    import numpy as np

    ground_classes = ground_classes or {
        "terrain", "road", "sidewalk", "railway", *LANDCOVER_PARTS
    }
    ground_colors = {
        tuple(PART_COLORS[name])
        for name in ground_classes
    }
    resolved = []
    cut_parts = 0
    for part in parts:
        colors = np.unique(
            np.asarray(part.visual.face_colors, dtype=np.uint8), axis=0
        )
        if (
            len(colors) != 1
            or tuple(int(value) for value in colors[0]) not in ground_colors
        ):
            resolved.append(part)
            continue
        relevant = [
            cutter for cutter in cutters
            if np.all(
                np.minimum(part.bounds[1], cutter.bounds[1])
                - np.maximum(part.bounds[0], cutter.bounds[0]) > 1e-9
            )
        ]
        if not relevant:
            resolved.append(part)
            continue
        target = part.copy()
        target.fix_normals(multibody=True)
        if not target.is_volume:
            resolved.append(part)
            continue
        result = trimesh.boolean.difference(
            [target, *relevant], engine="manifold"
        )
        if result.is_empty:
            continue
        result.fix_normals(multibody=True)
        result.visual.face_colors = colors[0]
        resolved.append(result)
        cut_parts += 1
    return resolved, cut_parts


def build_terrain_mesh(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    scale: float = 1.0,
    osm_features: Scene | None = None,
    surface_depth_mode: str = "fixed",
    surface_depth_m: float = 5.0,
) -> trimesh.Trimesh:
    """Build terrain and element classes as adjacent printable solids."""
    if not dem_points:
        return trimesh.Trimesh()
    parts = _build_terrain_parts(
        bbox,
        dem_points,
        osm_features if osm_features is not None else Scene.from_geojson({}),
        surface_depth_mode=surface_depth_mode,
        surface_depth_m=surface_depth_m,
    )
    if not parts:
        return trimesh.Trimesh()
    mesh = trimesh.util.concatenate(list(parts.values()))
    mesh.apply_scale(scale)
    return mesh


def condition_dem(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    scene: Scene,
    render_defaults: MeshSettings | None = None,
    *,
    water_scene: Scene | None = None,
    include_buildings: bool = True,
    include_water: bool = True,
    include_sea: bool = True,
    include_lakes: bool = True,
    include_rivers: bool = True,
):
    """Condition the DEM to water and buildings, in the order they depend on.

    1. Sea and lakes take their flat levels, so bathymetry under a pier,
       platform or stilt house never becomes a building's ground.
    2. Buildings rebuild and level their ground and plan their pads on it
       (``condition_dem_to_buildings``, on ``scene``).
    3. The full water conditioning (on ``water_scene``, ``scene`` if not
       given) runs again: it adds the rivers and puts back on the sea level
       any sea sample the pad levelling moved.

    Returns ``(dem_points, stats, plan, render_defaults)``. ``stats`` keeps
    the first pass's sea and lake reports; ``coast.reset_after_buildings``
    counts the sea samples step 3 put back, and
    ``building_pads.below_final_ground`` the pads the final ground buries.
    The preview and the export mesher share this.
    """
    from .buildings import condition_dem_to_buildings, pads_below_ground

    water_scene = water_scene if water_scene is not None else scene
    water = dict(include_water=include_water, include_sea=include_sea,
                 include_lakes=include_lakes)
    dem_points, stats, _defaults = condition_dem_to_water(
        bbox, dem_points, water_scene, render_defaults, include_rivers=False, **water)
    dem_points, building_stats, plan = condition_dem_to_buildings(
        bbox, dem_points, scene, render_defaults, include_buildings=include_buildings,
    )
    stats.update(building_stats)
    dem_points, final, render_defaults = condition_dem_to_water(
        bbox, dem_points, water_scene, render_defaults, include_rivers=include_rivers, **water)
    if "coast" in stats and "coast" in final:
        stats["coast"]["reset_after_buildings"] = final["coast"]["sea_samples_set_to_datum"]
    for key, report in final.items():
        stats.setdefault(key, report)
    if plan is not None and plan.pads and "building_pads" in stats:
        stats["building_pads"]["below_final_ground"] = pads_below_ground(
            bbox, dem_points, plan.pads)
    return dem_points, stats, plan, render_defaults


def condition_dem_to_water(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    scene: Scene,
    render_defaults: MeshSettings | None = None,
    *,
    include_water: bool = True,
    include_sea: bool = True,
    include_lakes: bool = True,
    include_rivers: bool = True,
) -> tuple[list[dict[str, float]], dict, dict]:
    """Condition a DEM to the model's flat sea and lake levels, then to
    rivers that never flow uphill (``rivers.condition_dem_to_rivers``).

    Returns ``(dem_points, stats, render_defaults)``. The export mesher and
    the preview share this so both see the same terrain. ``render_defaults``
    gains ``sea_datum_applied_m`` once the sea datum has been applied.
    """
    stats: dict = {}
    render_defaults = render_defaults or NEUTRAL_SETTINGS
    if not include_water or not dem_points:
        return dem_points, stats, render_defaults
    sea, levels = None, []
    if include_sea:
        sea = _sea_reference_geometry(bbox, scene)
        if sea is not None and not sea.is_empty:
            datum_m = float(render_defaults.sea_level_offset_m)
            dem_points, stats["coast"] = _condition_coastal_dem(
                bbox, dem_points, sea, datum_m,
                float(render_defaults.coast_adjust_distance_m),
                float(render_defaults.coast_bank_blend_distance_m),
            )
            render_defaults = dataclasses.replace(render_defaults, sea_datum_applied_m=datum_m)
    if include_lakes:
        try:
            zones = _surface_zones(
                bbox, scene, include_roads=False, include_railways=False,
                include_structures=False, include_sea=include_sea,
                include_rivers=False, render_defaults=render_defaults,
            )
            still = zones.get("still_water_support")
            sea_support = zones.get("sea_support")
            levels = _flat_water_components(
                still, dem_points, sea_support,
                _sea_datum_m(render_defaults),
            )
            dem_points, lake_report = _condition_lake_dem(
                dem_points, levels, sea_support,
            )
        except Exception as exc:
            record("terrain", exc, outcome=FALLBACK)
            lake_report = None
        if lake_report and lake_report["bathymetry_samples_excluded"]:
            stats["lakes"] = lake_report
    if include_rivers:
        from .rivers import condition_dem_to_rivers

        lakes = [(polygon, level) for polygon, level in levels
                 if sea is None or sea.is_empty or not polygon.intersects(sea)]
        dem_points, stats["rivers"] = condition_dem_to_rivers(
            bbox, dem_points, scene, render_defaults,
            sea=sea if sea is not None and not sea.is_empty else None,
            sea_level_m=_sea_datum_m(render_defaults), lakes=lakes,
        )
    return dem_points, stats, render_defaults


def _cut_building_gap_holes(
    terrain: trimesh.Trimesh,
    jobs: list[tuple[object, float]],
    bbox: BBoxMetrics,
    horizontal_gap_m: float,
    vertical_gap_m: float,
    scale: float,
    minimum_wall_mm: float,
) -> tuple[trimesh.Trimesh, int, int]:
    """Cut a directionally expanded terrain hole around each building.

    Each job is a lon/lat support outline and the flat underside of the
    building block that enters the terrain there.  Returns the cut terrain and
    how many holes were cut or skipped.  Units are metres, with the terrain
    mesh already multiplied by ``scale``.
    """
    from shapely.geometry import box

    origin = _origin(bbox)
    patch = box(bbox.west, bbox.south, bbox.east, bbox.north)
    ceiling = float(terrain.bounds[1][2]) / scale + 0.01
    # Keep a printable layer of terrain below the deepest hole.
    lowest_hole = (
        float(terrain.bounds[0][2]) + minimum_wall_mm
    ) / scale
    def hole_for(support, bottom_z):
        outline = _expand_outline(support, horizontal_gap_m, origin, patch)
        vertices: list[list[float]] = []
        faces: list[list[int]] = []
        if not outline.is_empty:
            _append_profiled_triangles(
                outline, origin, lambda _lon, _lat: ceiling,
                vertices, faces, {},
            )
        if not faces:
            return None
        hole = _close_terrain_surface(
            vertices, faces, _surface_boundary_edges(faces),
            max(bottom_z - vertical_gap_m, lowest_hole),
        )
        hole.merge_vertices()
        hole.fix_normals()
        hole.apply_scale(scale)
        return hole if hole.is_volume else None

    def subtract(target, holes):
        try:
            result = trimesh.boolean.difference([target, *holes], engine="manifold")
            result.fix_normals(multibody=True)
        except Exception as exc:
            record("terrain", exc, outcome=FALLBACK)
            return None
        if result.is_empty or not result.is_watertight:
            return None
        result.visual.face_colors = PART_COLORS["terrain"]
        return result

    holes = [hole_for(support, bottom_z) for support, bottom_z in jobs]
    target = terrain.copy()
    target.fix_normals(multibody=True)
    usable = [hole for hole in holes if hole is not None]
    if target.is_volume and usable:
        # All sockets in one boolean: one pass over the terrain instead of
        # one per building.
        result = subtract(target, usable)
        if result is not None:
            missing = len(holes) - len(usable)
            if missing:
                logger.warning("Assembly gap not applied to %d building holes", missing)
            return result, len(usable), missing
    # Fall back to one at a time, so a single bad hole only skips itself.
    current, cut_count, failed_count = target, 0, 0
    for hole in holes:
        result = subtract(current, [hole]) if hole is not None and current.is_volume else None
        if result is None:
            failed_count += 1
            logger.warning("Assembly gap not applied to a building hole")
            continue
        current = result
        cut_count += 1
    return current, cut_count, failed_count


def _build_terrain_parts(
    bbox: BBoxMetrics,
    dem_points: list[dict[str, float]],
    osm_features: Scene,
    integrate_recesses: bool = True,
    **kwargs,
) -> dict[str, trimesh.Trimesh]:
    """Build terrain and the requested surface representation.

    Separate-semantic output cuts full slots for independently printable,
    coloured surface inserts. Single-solid output instead subtracts only the
    void above a recessed surface and returns raised surface features as solids
    to add. It never removes and then adds back the same occupied volume.
    """
    from shapely.geometry import box

    # Fixed-depth inserts must leave terrain below their bottoms: a base only
    # 1% of the patch size is often shallower than the default five-metre
    # insert depth plus a water recess, which would turn every fixed-depth
    # road or sea into a to-bottom cut.
    defaults = kwargs.get("render_defaults") or NEUTRAL_SETTINGS
    recesses = (
        float(defaults.road_recess_m),
        float(defaults.road_recess_m) - (
            float(defaults.sidewalk_curb_reveal_m)
            if defaults.sidewalk_style in {"curb", "raised"}
            else 0.0
        ),
        float(defaults.still_water_recess_m),
        float(defaults.flowing_water_recess_m),
    )
    requested_horizontal_gap_m = float(kwargs.pop("assembly_horizontal_gap_m", 0.0))
    requested_vertical_gap_m = float(kwargs.pop("assembly_vertical_gap_m", 0.0))
    minimum_wall_m = float(kwargs.pop("minimum_wall_m", 0.0))
    single_solid = integrate_recesses and (
        defaults.assembly_mode == "single_watertight_solid"
    )
    if single_solid:
        # Terrain and solids are unioned, so no clearance is wanted.
        requested_horizontal_gap_m = 0.0
        requested_vertical_gap_m = 0.0
    if single_solid and kwargs.get("surface_depth_mode") == "flat_fixed":
        # A single solid has no separate undersides to flatten or insert.
        kwargs = {**kwargs, "surface_depth_mode": "bottom"}
    relief_floor_override = (
        -(
            max(float(kwargs.get("surface_depth_m", 5.0)),
                float(defaults.landcover_depth_m or 0.0))
            + max(0.0, *recesses)
            + requested_vertical_gap_m
            + _min_subsurface_m(defaults)
        )
        if kwargs.get("surface_depth_mode", "fixed") == "fixed" else None
    )

    base_parts = _build_surface_meshes(
        bbox,
        dem_points,
        osm_features,
        terrain_geometry=box(bbox.west, bbox.south, bbox.east, bbox.north),
        relief_floor_override=relief_floor_override,
        assembly_vertical_gap_m=requested_vertical_gap_m,
        **kwargs,
    )
    terrain = base_parts.get("terrain")
    if terrain is None or terrain.is_empty:
        return {}

    surface_meshes = _build_surface_meshes(
        bbox, dem_points, osm_features,
        relief_floor_override=relief_floor_override,
        preserve_water_categories=single_solid,
        assembly_vertical_gap_m=requested_vertical_gap_m,
        **kwargs,
    )
    inserts = {
        category: part
        for category, part in surface_meshes.items()
        if not part.is_empty
    }

    surface_depths = {
        "road": float(defaults.road_recess_m),
        "sidewalk": float(defaults.road_recess_m) - (
            float(defaults.sidewalk_curb_reveal_m)
            if defaults.sidewalk_style in {"curb", "raised"}
            else 0.0
        ),
        "railway": float(defaults.railway_offset_m),
        "water_flat": float(defaults.still_water_recess_m),
        "water_flow": float(defaults.flowing_water_recess_m),
    }
    if single_solid:
        recessed = {
            category: part
            for category, part in inserts.items()
            if surface_depths.get(category, 0.0) > 0.0
        }
        raise_profile = kwargs.get("surface_raise")
        additions = {
            category: part
            for category, part in inserts.items()
            if surface_depths.get(category, 0.0) < 0.0
            or (
                raise_profile is not None
                and _RAISED_CATEGORY_FAMILY.get(category) is not None
                and raise_profile.raises(_RAISED_CATEGORY_FAMILY[category])
            )
        }
        cutters = [
            (category, cutter)
            for category, part in recessed.items()
            for component in split_mesh(part)
            if (cutter := _surface_recess_volume(
                component, float(terrain.bounds[1][2])
            )) is not None
        ]
    else:
        additions = inserts
        applied_horizontal_gap_m, gap_reduced = _resolve_assembly_gap(
            inserts, requested_horizontal_gap_m, minimum_wall_m,
        )
        ceiling = float(terrain.bounds[1][2])
        expanded_inserts = {}
        if applied_horizontal_gap_m > 0 or requested_vertical_gap_m > 0:
            expanded_inserts = {
                category: part
                for category, part in _build_surface_meshes(
                    bbox, dem_points, osm_features,
                    relief_floor_override=relief_floor_override,
                    expand_by_m=applied_horizontal_gap_m,
                    lower_by_m=requested_vertical_gap_m,
                    **kwargs,
                ).items()
                if not part.is_empty
            }
        cutters = []
        exact_cutters = 0
        fallback_cutters = 0
        for category, part in inserts.items():
            # The hole is the insert's outline offset by the gap, built with
            # the same surface rules; one unusable volume keeps the category's
            # plain holes.
            expanded = expanded_inserts.get(category)
            volumes = [
                _surface_cut_volume(component, ceiling)
                for component in split_mesh(expanded)
            ] if expanded is not None else []
            if volumes and all(volume is not None for volume in volumes):
                cutters.extend((category, volume) for volume in volumes)
                exact_cutters += len(volumes)
                continue
            components = split_mesh(part)
            if applied_horizontal_gap_m > 0 or requested_vertical_gap_m > 0:
                fallback_cutters += len(components)
                logger.warning(
                    "Assembly gap not applied to %s holes", category
                )
            for component in components:
                cutter = _surface_cut_volume(component, ceiling)
                if cutter is not None:
                    cutters.append((category, cutter))
        assembly_gap_report = {
            "requested_horizontal_m": requested_horizontal_gap_m,
            "applied_horizontal_m": (
                applied_horizontal_gap_m if exact_cutters else 0.0
            ),
            "requested_vertical_m": requested_vertical_gap_m,
            "applied_vertical_m": (
                requested_vertical_gap_m if exact_cutters else 0.0
            ),
            # The horizontal clearance, under the names the mesh report reads.
            "requested_m": requested_horizontal_gap_m,
            "applied_m": applied_horizontal_gap_m if exact_cutters else 0.0,
            "reduced_to_preserve_terrain": gap_reduced,
            "holes_with_gap": exact_cutters,
            "holes_without_gap": fallback_cutters,
        }
    if cutters:
        base_terrain = terrain.copy()

        def cut_terrain(cut_volumes):
            # Applying all route cutters in one manifold operation can erase
            # an otherwise valid terrain body.  Cutting each closed insert in
            # a stable order has the same geometric meaning and avoids that
            # multi-cutter engine failure.
            cut = base_terrain.copy()
            for _category, volume in cut_volumes:
                if cut.is_empty:
                    break
                cut = trimesh.boolean.difference([cut, volume], engine="manifold")
            # Manifold may intentionally return coincident vertices where
            # closed terrain components touch at only a point.  Welding those
            # vertices changes the topology: the affected components become
            # non-manifold and are then rejected below.  This happened when a
            # footway met the corner of a surface parking area, leaving only
            # tiny terrain fragments in the export.  Boolean output already
            # has indexed, closed shells, so preserve its vertex separation.
            cut.fix_normals(multibody=True)
            components = [
                component for component in split_mesh(cut)
                # Boolean winding metadata can be temporarily inconsistent
                # on a terrain component with many route cuts.  A closed,
                # finite-volume component is still valid terrain; discarding
                # it here was the direct cause of the missing terrain.
                if component.is_watertight and abs(float(component.volume)) > 1e-9
            ]
            return (
                trimesh.util.concatenate(components)
                if components else trimesh.Trimesh()
            )

        def cut_terrain_at_once(cut_volumes):
            # One union of every cutter, then one difference: hundreds of
            # land-cover and road holes cost one pass over the terrain
            # instead of one each. Accepted only when the terrain kept is its
            # volume minus its overlap with the cutters; otherwise (a body
            # erased by the engine) the cutters go one at a time.
            volumes = [volume for _category, volume in cut_volumes]
            union = trimesh.boolean.union(volumes, engine="manifold") if len(volumes) > 1 else volumes[0]
            if union.is_empty or not union.is_volume:
                return None
            cut = trimesh.boolean.difference([base_terrain.copy(), union], engine="manifold")
            cut.fix_normals(multibody=True)
            components = [
                component for component in split_mesh(cut)
                if component.is_watertight and abs(float(component.volume)) > 1e-9
            ]
            if not components:
                return None
            kept = sum(abs(float(component.volume)) for component in components)
            overlap = trimesh.boolean.intersection([base_terrain.copy(), union], engine="manifold")
            whole = abs(float(base_terrain.volume))
            expected = whole - (abs(float(overlap.volume)) if not overlap.is_empty else 0.0)
            if abs(kept - expected) > max(1e-6, 1e-5 * whole):
                return None
            return trimesh.util.concatenate(components)

        try:
            terrain = None
            try:
                terrain = cut_terrain_at_once(cutters)
            except Exception as exc:
                record("terrain", exc, outcome=FALLBACK)
                logger.warning("Terrain cut in one pass failed; cutting one at a time")
            if terrain is None:
                terrain = cut_terrain(cutters)
            terrain.visual.face_colors = PART_COLORS["terrain"]
        except Exception:
            raise RuntimeError("Terrain Boolean cut failed")
    if not single_solid:
        terrain.metadata["assembly_gap"] = assembly_gap_report
    if single_solid:
        integrated_counts: dict[str, int] = {}
        for category, part in recessed.items():
            output_category = (
                "water" if category.startswith("water_") else category
            )
            integrated_counts[output_category] = (
                integrated_counts.get(output_category, 0)
                + count_components(part)
            )
        terrain.metadata["integrated_recess_counts"] = integrated_counts
        water_additions = [
            part for category, part in additions.items()
            if category.startswith("water_")
        ]
        additions = {
            category: part for category, part in additions.items()
            if not category.startswith("water_")
        }
        if water_additions:
            additions["water"] = trimesh.util.concatenate(water_additions)
    return {"terrain": terrain, **additions}
