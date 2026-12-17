"""Land cover: OSM areas sorted into classes and drawn in materials.

A *class* is one OSM tag value (``leisure=park``, ``landuse=industrial`` …;
the table is ``LANDCOVER_CLASSES`` in render_profiles). The profile maps each
class to one of the user's *materials* (a colour and a filament slot) or to
``off``. Where areas overlap the more specific class wins
(``CLASS_PRECEDENCE``): a garden in a park stays a garden, a wood on farmland
stays wood.

One material can be the terrain's own (``landcover.terrain_material``): its
areas then need no inset, and unmapped ground takes its colour too. ``auto``
picks the material covering most of the *visible* ground (the patch minus
roads, sidewalks, railways, water, water-side structures and buildings);
unmapped ground competes as ``plain``, which keeps the terrain colour and
makes every material an inset. The choice is made once per patch, before
tiling, and ``/extract`` and export share it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..render_profiles import LANDCOVER_CLASSES, MeshSettings
from .geo import EARTH_RADIUS_M
from .geometry_errors import FALLBACK, record

# Most specific first: where areas overlap the earlier class wins.
CLASS_PRECEDENCE = tuple(name for name, _key, _label, _material in LANDCOVER_CLASSES)
_CLASS_OF = {(key, name): name for name, key, _label, _material in LANDCOVER_CLASSES}
_KEYS = sorted({key for _name, key, _label, _material in LANDCOVER_CLASSES})


def landcover_class(tags: dict[str, Any]) -> str | None:
    """Return the land-cover class of raw OSM tags, or ``None``.

    A class is one tag value; a feature carrying several takes the most
    specific (``CLASS_PRECEDENCE``).
    """
    found = [_CLASS_OF[(key, tags[key])] for key in _KEYS if (key, tags.get(key)) in _CLASS_OF]
    if not found:
        return None
    return min(found, key=CLASS_PRECEDENCE.index)


@dataclass
class LandcoverPlan:
    """Land-cover regions of one patch and the terrain's material."""
    # Material → its region (lon/lat), clipped to the patch, overlaps resolved.
    regions: dict[str, Any] = field(default_factory=dict)
    terrain_material: str = "plain"
    stats: dict[str, Any] = field(default_factory=dict)

    def insets(self) -> dict[str, Any]:
        """Regions drawn as inset solids: all but the terrain's material."""
        return {name: geometry for name, geometry in self.regions.items()
                if name != self.terrain_material}


def m2_per_deg2(latitude: float) -> float:
    """Square metres in one square degree of lon/lat near ``latitude``."""
    k = math.pi / 180.0 * EARTH_RADIUS_M
    return k * k * math.cos(math.radians(latitude))


def patch_outline(patch, *, rotated: bool = True):
    """The patch shape as a lon/lat polygon.

    ``rotated=False`` gives it in the axis-aligned frame export works in
    (``normalise_patch_data``).
    """
    from shapely.geometry import Polygon
    from .finishing import outline_polygon

    local = outline_polygon(getattr(patch, "shape", "rectangle"), patch.width_m, patch.height_m)
    lon0, lat0 = patch.center.lon, patch.center.lat
    kx = math.pi / 180.0 * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    ky = math.pi / 180.0 * EARTH_RADIUS_M
    angle = math.radians(patch.rotation_deg if rotated else 0.0)
    cos, sin = math.cos(angle), math.sin(angle)
    points = []
    for u, v in local.exterior.coords:
        x, y = u * cos + v * sin, -u * sin + v * cos
        points.append((lon0 + x / kx, lat0 + y / ky))
    return Polygon(points)


def _polygonal(geometry):
    from shapely.geometry import MultiPolygon, Polygon

    if geometry is None or geometry.is_empty:
        return None
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    parts = [g for g in getattr(geometry, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not parts:
        return None
    from shapely.ops import unary_union
    return unary_union(parts)


def covered_ground(bbox, scene, render_defaults: MeshSettings | None, layers) -> Any:
    """What hides the ground: surface zones and building footprints (lon/lat)."""
    from shapely.ops import unary_union
    from .surfaces import _surface_zones

    zones = _surface_zones(
        bbox, scene,
        include_roads=layers.roads, include_water=layers.water,
        include_sea=layers.sea, include_rivers=layers.rivers,
        include_lakes=layers.lakes, include_railways=layers.railways,
        include_structures=layers.structures, render_defaults=render_defaults,
    )
    parts = [zones.get(name) for name in (
        "road", "sidewalk", "railway", "embedded_tram", "water", "water_structure",
    )]
    if layers.buildings:
        parts.append(building_footprints(scene))
    parts = [p for p in parts if p is not None and not p.is_empty]
    if not parts:
        return None
    return unary_union([p.buffer(0) for p in parts])


def plan_landcover(scene, outline, profile, *, covered=None) -> LandcoverPlan:
    """Resolve land-cover regions and the terrain material for one patch.

    ``outline`` is the patch polygon in the scene's lon/lat frame; ``covered``
    what hides the ground there (``covered_ground``).
    """
    from shapely.geometry import shape
    from shapely.ops import unary_union

    setting = profile.landcover.terrain_material
    classes = profile.landcover.classes
    by_class: dict[str, list] = {}
    for feature in scene.features:
        if feature.rule.family != "landcover" or not feature.is_renderable:
            continue
        name = landcover_class(feature.tags)
        if name is None or classes.get(name, "off") == "off":
            continue
        try:
            geometry = _polygonal(shape(feature.geometry))
        except Exception as exc:
            record("landcover", exc, feature)
            continue
        if geometry is None:
            continue
        geometry = geometry.buffer(0).intersection(outline)
        if not geometry.is_empty:
            by_class.setdefault(name, []).append(geometry)

    scale = m2_per_deg2(outline.centroid.y)
    claimed = None
    class_regions: dict[str, Any] = {}
    for name in CLASS_PRECEDENCE:
        if name not in by_class:
            continue
        region = unary_union(by_class[name])
        if claimed is not None:
            region = region.difference(claimed)
        region = _polygonal(region)
        if region is None:
            continue
        class_regions[name] = region
        claimed = region if claimed is None else claimed.union(region)

    regions: dict[str, Any] = {}
    for name, region in class_regions.items():
        material = classes[name]
        regions[material] = region if material not in regions else regions[material].union(region)

    visible = outline if covered is None else outline.difference(covered)
    visible_m2 = visible.area * scale
    coverage = {material: region.intersection(visible).area * scale
                for material, region in regions.items()}
    coverage["plain"] = max(0.0, visible_m2 - sum(coverage.values()))
    if setting == "auto":
        # Ties go to plain terrain, then to material order.
        terrain = max(coverage, key=lambda name: (coverage[name], name == "plain"))
    else:
        terrain = setting
    stats = {
        "terrain_material": terrain,
        "terrain_material_setting": setting,
        "visible_ground_m2": round(visible_m2, 1),
        "coverage_m2": {name: round(value, 1) for name, value in coverage.items()},
        "coverage_share": {
            name: round(value / visible_m2, 4) if visible_m2 > 0 else 0.0
            for name, value in coverage.items()
        },
        "classes_m2": {name: round(region.area * scale, 1)
                       for name, region in class_regions.items()},
        "features": sum(len(items) for items in by_class.values()),
    }
    return LandcoverPlan(regions=regions, terrain_material=terrain, stats=stats)


def regions_geojson(plan: LandcoverPlan) -> dict[str, Any]:
    """The plan for the viewer: one feature per material, plus the choice."""
    from shapely.geometry import mapping

    return {
        "terrain_material": plan.terrain_material,
        "regions": {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"material": name},
                 "geometry": mapping(geometry)}
                for name, geometry in plan.regions.items()
            ],
        },
        "stats": plan.stats,
    }


def _to_metres(geometry, origin_lat: float):
    from shapely import affinity

    k = math.pi / 180.0 * EARTH_RADIUS_M
    return affinity.scale(geometry, xfact=k * math.cos(math.radians(origin_lat)),
                          yfact=k, origin=(0, 0))


def _to_degrees(geometry, origin_lat: float):
    from shapely import affinity

    k = math.pi / 180.0 * EARTH_RADIUS_M
    return affinity.scale(geometry, xfact=1.0 / (k * math.cos(math.radians(origin_lat))),
                          yfact=1.0 / k, origin=(0, 0))


def part_slots(profile) -> dict[str, str]:
    """Material → land-cover part slot (``landcover_nn``), in list order."""
    from .parts import LANDCOVER_PARTS

    return {name: LANDCOVER_PARTS[index]
            for index, name in enumerate(profile.landcover.materials)}


def inset_geometries(plan: LandcoverPlan, profile, *, covered=None, buildings=None,
                     minimum_width_m: float = 0.0, building_gap_m: float = 0.0):
    """The regions export draws as inset solids, by part slot.

    Each is the material's region minus what hides the ground (``covered``),
    and minus building footprints (``buildings``) grown by the horizontal
    assembly gap, so a land-cover part never meets a building's socket.
    Pieces narrower than ``minimum_width_m`` are dropped (morphological
    opening): they could not be printed. Returns ``(insets, report)``.
    """
    from shapely.ops import unary_union

    slots = part_slots(profile)
    report: dict[str, Any] = {"materials": {}, "dropped_narrow_m2": 0.0}
    if not plan.insets():
        return {}, report
    lat = next(iter(plan.regions.values())).centroid.y
    scale = m2_per_deg2(lat)
    blockers = []
    if covered is not None and not covered.is_empty:
        blockers.append(covered)
    if buildings is not None and not buildings.is_empty:
        grown = buildings
        if building_gap_m > 0:
            grown = _to_degrees(_to_metres(buildings, lat).buffer(building_gap_m), lat)
        blockers.append(grown)
    blocker = unary_union(blockers) if blockers else None
    insets = {}
    for material, region in plan.insets().items():
        visible = region.difference(blocker) if blocker is not None else region
        kept = visible
        if minimum_width_m > 0 and not visible.is_empty:
            half = minimum_width_m / 2.0
            metric = _to_metres(visible, lat)
            opened = metric.buffer(-half, join_style="mitre").buffer(half, join_style="mitre")
            kept = _to_degrees(opened.intersection(metric), lat)
        kept = _polygonal(kept)
        dropped = max(0.0, (visible.area - (kept.area if kept is not None else 0.0)) * scale)
        report["dropped_narrow_m2"] += dropped
        report["materials"][material] = {
            "part": slots[material],
            "area_m2": round((kept.area if kept is not None else 0.0) * scale, 1),
            "pieces": len(getattr(kept, "geoms", [kept])) if kept is not None else 0,
            "dropped_narrow_m2": round(dropped, 1),
        }
        if kept is not None and not kept.is_empty:
            insets[slots[material]] = kept
    report["dropped_narrow_m2"] = round(report["dropped_narrow_m2"], 1)
    return insets, report


def building_footprints(scene) -> Any:
    """Union of the drawn, above-ground building footprints (lon/lat)."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    parts = []
    for feature in scene.features:
        if feature.rule.family != "building" or not feature.is_renderable:
            continue
        if feature.tags.get("location") in ("underground", "underwater"):
            continue
        try:
            geometry = _polygonal(shape(feature.geometry))
        except Exception as exc:
            record("landcover", exc, feature, outcome=FALLBACK)
            continue
        if geometry is not None:
            parts.append(geometry.buffer(0))
    return unary_union(parts) if parts else None


def export_part_display(profile, plan: LandcoverPlan | None) -> dict[str, dict[str, Any]]:
    """Name, colour and filament slot of each part as the files show it.

    Fixed parts take ``output.part_colors``/``part_extruders``; land-cover
    slots of the materials drawn as insets take their material's (the rest
    are left out, so files declare only what they hold); the terrain takes
    its material's when one is the terrain's own.
    """
    output = profile.output
    display = {
        name: {"name": name, "color": color, "extruder": output.part_extruders.get(name, 0)}
        for name, color in output.part_colors.items()
    }
    materials = profile.landcover.materials
    drawn = plan.insets() if plan is not None else {}
    for material, part in part_slots(profile).items():
        if material in drawn:
            display[part] = {"name": material, "color": materials[material].color,
                             "extruder": materials[material].extruder}
    if plan is not None and plan.terrain_material in materials:
        chosen = materials[plan.terrain_material]
        display["terrain"] = {"name": "terrain", "color": chosen.color, "extruder": chosen.extruder}
    return display
