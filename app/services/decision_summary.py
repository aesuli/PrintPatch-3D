"""Profile-level inclusion decisions shared by extract, preview and export.

The pre-export summary, the browser preview and the export statistics all read
the reports produced here, so a feature is never shown as included in one place
and omitted in another.
"""
from __future__ import annotations

from typing import Any

from ..render_profiles import RenderProfile
from .landcover import landcover_class
from .features import feature_decision_report
from .scene import Scene, SceneFeature

CATEGORIES = ("buildings", "roads", "railways", "water", "walls", "structures", "landcover")

_FAMILY_CATEGORY = {
    "building": "buildings",
    "road": "roads",
    "railway": "railways",
    "water": "water",
    "structure": "structures",
    "landcover": "landcover",
}

# Reasons are stable identifiers; labels are what people read.
REASON_LABELS = {
    "buildings_disabled": "Buildings are turned off",
    "roads_disabled": "Roads are turned off",
    "railways_disabled": "Railways are turned off",
    "water_disabled": "Water is turned off",
    "walls_disabled": "Walls are turned off",
    "sea_disabled": "Sea is turned off",
    "rivers_disabled": "Rivers and streams are turned off",
    "lakes_disabled": "Lakes and reservoirs are turned off",
    "structures_disabled": "Water-side structures are turned off",
    "transport_category_disabled": "Road or aeroway category is turned off",
    "minor_waterway_at_scale": "Streams, ditches and drains are left out at this scale",
    "fence_policy_off": "Fences are not modelled by this profile",
    "hedge_policy_off": "Hedges are not modelled by this profile",
    "wall_policy_off": "Walls are not modelled by this profile",
    "city_wall_policy_off": "City walls are not modelled by this profile",
    "retaining_wall_policy_off": "Retaining walls are not modelled by this profile",
    "road_tunnel": "Road runs in a tunnel",
    "rail_platform_underground": "Platform is underground",
    "road_vertical_conflict": "Road is tagged as both bridge and tunnel",
    "steps_policy_omit": "Steps are omitted by this profile",
    "unsupported_family": "Feature type is not modelled",
    "landcover_disabled": "Land cover is turned off",
    "landcover_unclassified": "Land-cover type is not modelled",
    "landcover_class_off": "This land-cover class is set to off",
    "below_minimum_wall": "Narrower than the printer's minimum wall",
}

# Print-scale generalisation (G): what changed a rendered feature.
GENERALISATION_LABELS = {
    "widened_to_minimum_wall": "widened to the minimum wall",
    "trimmed_to_minimum_wall": "trimmed to the minimum wall",
    "inferred_sidewalk_band": "given inferred sidewalk bands",
    "point_as_pin": "drawn as a pin from a point",
}

_PREVIEW_SHOWN = {
    "buildings": "Buildings as extruded footprints at their resolved heights.",
    "roads": "Roads, paths and aeroways as flat surfaces at their resolved widths.",
    "railways": "Railways, tramways and platforms as flat surfaces.",
    "water": "Sea shoreline, rivers, canals, lakes and reservoirs.",
    "walls": "Walls and mapped fences or hedges as lines.",
    "structures": "Piers, breakwaters and other water-side structures.",
    "landcover": "Woods, parks, fields and other areas painted in their materials.",
}
_PREVIEW_NOT_SHOWN = (
    "Bridge decks, supports, tunnel entrances and vertical stacking.",
    "Recesses, sidewalks, rail indications and the assembly gap (roads, rail "
    "and water are painted on the terrain in the approximate 3D view).",
    "Generate the model and switch to Exact in the 3D view to see all of it.",
)


def evaluate_scene(scene: Scene, profile: RenderProfile,
                   mm_per_m: float = 1.0) -> list[dict[str, Any]]:
    """Return one inclusion report per scene feature, in scene order."""
    layers = profile.layers
    defaults = profile.mesh_settings(mm_per_m)
    return [
        feature_decision_report(
            feature, defaults,
            include_sea=layers.sea, include_rivers=layers.rivers,
            include_lakes=layers.lakes, include_structures=layers.structures,
        )
        for feature in scene.features
    ]


def category_of(feature: SceneFeature) -> str | None:
    if feature.rule.scene_type == "Barrier":
        return "walls"
    if feature.rule.family == "landcover" and landcover_class(feature.tags) is None:
        return None
    return _FAMILY_CATEGORY.get(feature.rule.family)


def inclusion_of(report: dict[str, Any]) -> dict[str, Any]:
    """Collapse a decision report to the status and reason a client displays."""
    status = report["status"]
    decisions = report["decisions"]
    matching = [item for item in decisions if item["status"] == status] or decisions
    last = matching[-1] if matching else {}
    return {
        "status": status,
        "reason": last.get("reason"),
        "stage": last.get("stage"),
    }


def _printability_warnings(
    profile: RenderProfile, mm_per_m: float,
    print_size_mm: tuple[float, float] | None,
) -> list[dict[str, str]]:
    """Print settings below the printer's minimums, and bed fit."""
    warnings: list[dict[str, str]] = []
    printer, relief = profile.printer, profile.relief
    min_relief = printer.effective_minimum_relief_mm()
    min_wall = printer.effective_minimum_wall_mm()
    fields = type(relief).model_fields
    too_low = [
        fields[name].title
        for name in ("road_recess_mm", "railway_recess_mm", "still_water_recess_mm",
                     "flowing_water_recess_mm", "sidewalk_curb_reveal_mm",
                     "rail_indication_relief_mm")
        if 0 < abs(getattr(relief, name)) < min_relief
    ]
    if too_low:
        warnings.append({
            "code": "relief_below_minimum", "severity": "warning",
            "message": (
                f"Below the {min_relief:g} mm minimum relief, so they may not "
                f"show in the print: {', '.join(too_low)}."
            ),
        })
    # A raised line needs one extrusion width (FDM) or a few pixels (resin),
    # not a full wall.
    min_line = printer.minimum_line_mm()
    if (profile.layers.railways and profile.transport.railway_rail_indications
            and relief.rail_indication_width_mm < min_line):
        limit = (f"the {min_line:g} mm resin minimum line" if printer.is_resin()
                 else f"the {printer.nozzle_mm:g} mm nozzle")
        warnings.append({
            "code": "rail_indication_too_thin", "severity": "warning",
            "message": (
                f"Rail indications are {relief.rail_indication_width_mm:g} mm wide, "
                f"narrower than {limit}."
            ),
        })
    if printer.is_resin() and profile.base.hollow and not profile.base.vents:
        warnings.append({
            "code": "resin_hollow_without_vents", "severity": "warning",
            "message": (
                "The hollow base has no vent channels: on a resin printer the cavity "
                "seals against the build plate and acts as a suction cup."
            ),
        })
    if printer.is_resin() and profile.output.assembly_mode == "separate_semantic_solids":
        warnings.append({
            "code": "resin_separate_parts", "severity": "info",
            "message": (
                "Resin prints one material: separate parts only help if you print "
                "and paint them apart. One merged solid is simpler."
            ),
        })
    fallback_mm = profile.transport.fallback_road_width_m * mm_per_m
    if profile.layers.roads and fallback_mm < min_wall:
        warnings.append({
            "code": "roads_below_minimum_wall", "severity": "info",
            "message": (
                f"At this scale a {profile.transport.fallback_road_width_m:g} m road "
                f"prints {fallback_mm:.2f} mm wide, below the {min_wall:g} mm "
                "minimum wall."
            ),
        })
    if print_size_mm is not None:
        width, depth = sorted(print_size_mm, reverse=True)
        bed_w, bed_d = sorted((printer.bed_width_mm, printer.bed_depth_mm), reverse=True)
        if (width > bed_w or depth > bed_d) and profile.tiling.join != "none":
            warnings.append({
                "code": "split_into_tiles", "severity": "info",
                "message": (
                    f"The model is larger than the {printer.bed_width_mm:g} × "
                    f"{printer.bed_depth_mm:g} mm bed, so it will be split into tiles "
                    f"joined with {profile.tiling.join.replace('butt', 'flat butt joints')}."
                ),
            })
        elif width > bed_w or depth > bed_d:
            warnings.append({
                "code": "exceeds_bed", "severity": "warning",
                "message": (
                    f"The model is {print_size_mm[0]:.0f} × {print_size_mm[1]:.0f} mm, "
                    f"larger than the {printer.bed_width_mm:g} × "
                    f"{printer.bed_depth_mm:g} mm bed."
                ),
            })
    return warnings


def _profile_warnings(profile: RenderProfile) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    layers = profile.layers
    enabled = [name for name in type(layers).model_fields if getattr(layers, name)]
    if not enabled:
        warnings.append({
            "code": "nothing_enabled", "severity": "error",
            "message": "Every layer is turned off, so the export would be empty.",
        })
    elif not layers.terrain:
        warnings.append({
            "code": "terrain_disabled", "severity": "warning",
            "message": "Terrain is turned off: features are exported without a ground surface.",
        })
    if profile.terrain.elevation_mode == "flat":
        warnings.append({
            "code": "flat_terrain", "severity": "info",
            "message": "Flat terrain is selected, so elevation data is not used.",
        })
    if profile.output.assembly_mode == "single_watertight_solid":
        warnings.append({
            "code": "single_solid_validated", "severity": "info",
            "message": (
                "Merged output is checked for watertightness; the export "
                "fails if the parts cannot be joined into one solid."
            ),
        })
    return warnings


def build_decision_summary(
    scene: Scene,
    profile: RenderProfile,
    reports: list[dict[str, Any]] | None = None,
    *,
    dem_resolution_m: float | None = None,
    mm_per_m: float = 1.0,
    print_size_mm: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Summarise what the resolved profile includes, infers and omits."""
    reports = reports if reports is not None else evaluate_scene(scene, profile, mm_per_m)
    categories = {
        name: {"included": 0, "generalised": 0, "omitted": 0, "inferred": 0}
        for name in CATEGORIES
    }
    omitted: dict[str, dict[str, Any]] = {}
    inferred: dict[str, int] = {}
    generalised: dict[str, int] = {}
    below_minimum = 0
    not_modelled = 0
    for feature, report in zip(scene.features, reports):
        category = category_of(feature)
        if category is None:
            not_modelled += 1
            continue
        bucket = categories[category]
        if report["status"] == "omitted":
            bucket["omitted"] += 1
            inclusion = inclusion_of(report)
            entry = omitted.setdefault(inclusion["reason"] or "omitted", {
                "reason": inclusion["reason"] or "omitted",
                "label": REASON_LABELS.get(
                    inclusion["reason"], (inclusion["reason"] or "Omitted").replace("_", " ")
                ),
                "stage": inclusion["stage"],
                "category": category,
                "count": 0,
            })
            entry["count"] += 1
            continue
        bucket["included"] += 1
        reasons = {item["reason"] for item in report["decisions"]}
        below_minimum += "printed_below_minimum_wall" in reasons
        if report["status"] == "generalised":
            bucket["generalised"] += 1
            for reason in reasons & set(GENERALISATION_LABELS):
                generalised[reason] = generalised.get(reason, 0) + 1
        names = {
            item["name"] for item in report["measurements"]
            if item["confidence"] == "inferred"
        }
        if names:
            bucket["inferred"] += 1
            for name in names:
                inferred[name] = inferred.get(name, 0) + 1

    totals = {
        key: sum(bucket[key] for bucket in categories.values())
        for key in ("included", "generalised", "omitted", "inferred")
    }
    totals["not_modelled"] = not_modelled

    warnings = _profile_warnings(profile)
    warnings += _printability_warnings(profile, mm_per_m, print_size_mm)
    for entry in sorted(omitted.values(), key=lambda item: -item["count"]):
        if entry["stage"] == "mesh" and entry["reason"] in REASON_LABELS:
            warnings.append({
                "code": entry["reason"], "severity": "info",
                "message": f"{entry['count']} feature(s) cannot be modelled: {entry['label'].lower()}.",
            })
    if totals["inferred"]:
        warnings.append({
            "code": "inferred_dimensions", "severity": "info",
            "message": (
                f"{totals['inferred']} feature(s) use inferred widths or "
                "heights from profile defaults rather than OSM tags."
            ),
        })
    if below_minimum:
        warnings.append({
            "code": "printed_below_minimum_wall", "severity": "info",
            "message": (
                f"{below_minimum} feature(s) print narrower than the minimum wall; "
                "Generalisation can widen or omit them."
            ),
        })
    if totals["generalised"]:
        parts = ", ".join(
            f"{count} {GENERALISATION_LABELS[reason]}"
            for reason, count in sorted(generalised.items(), key=lambda item: -item[1]))
        warnings.append({
            "code": "generalised_features", "severity": "info",
            "message": f"{totals['generalised']} feature(s) generalised: {parts}.",
        })

    layers = profile.layers
    enabled_categories = [name for name in CATEGORIES if getattr(layers, name)]
    return {
        "profile": {
            "name": profile.name, "schema_version": profile.schema_version,
        },
        "layers": layers.model_dump(mode="json"),
        "terrain": {
            "enabled": layers.terrain,
            "elevation_mode": profile.terrain.elevation_mode,
            "insert_depth_mode": profile.base.insert_depth_mode,
            "insert_depth_mm": profile.base.insert_depth_mm,
            "flat_segment_rise_mm": profile.base.flat_segment_rise_mm,
            "vertical_exaggeration": profile.relief.vertical_exaggeration,
            "base_thickness_mm": profile.base.thickness_mm,
            "dem_resolution_m": dem_resolution_m,
        },
        "categories": categories,
        "totals": totals,
        "generalisation": {"generalised": generalised, "printed_below_minimum_wall": below_minimum},
        "omitted": sorted(omitted.values(), key=lambda item: -item["count"]),
        "inferred": [
            {"measurement": name, "count": count}
            for name, count in sorted(inferred.items())
        ],
        "warnings": warnings,
        "preview": {
            "shown": [_PREVIEW_SHOWN[name] for name in enabled_categories],
            "not_shown": list(_PREVIEW_NOT_SHOWN),
        },
    }
