"""Rendering profiles: the data-only policy that controls a model.

Schema version 2 separates two kinds of value:

* **The place** (sections ``layers`` … ``barriers``): what to include and
  real-world fallback dimensions in metres (``_m``), used where OSM does not
  record a value.  They do not depend on the print scale.
* **The print** (sections ``base``, ``relief``, ``printer``, ``output``):
  values that exist only in the model, in printed millimetres (``_mm``), plus
  the unitless vertical exaggeration.  A profile therefore looks the same at
  every scale.

Section ``scale`` holds only the default scale the UI gives a patch when the
profile is chosen; the scale a model is built at is the request's
``mm_per_m``, which the patch owns.

The mesher works in world metres; :meth:`RenderProfile.mesh_settings`
flattens a profile into :class:`MeshSettings`, converting the print values
with the chosen ``mm_per_m``.

Field ``title``/``description`` and section ``group`` metadata drive the
settings dialog (``GET /profiles/schema``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import (BaseModel, ConfigDict, Field, field_validator,
                      model_validator)


PROFILE_SCHEMA_VERSION = 2

DEFAULT_ROAD_WIDTHS_M = {
    "motorway": 12.0, "motorway_link": 5.0, "trunk": 10.0,
    "trunk_link": 5.0, "primary": 8.0, "primary_link": 5.0,
    "secondary": 7.0, "secondary_link": 5.0, "tertiary": 6.0,
    "tertiary_link": 4.5, "unclassified": 5.5, "residential": 5.5,
    "living_street": 5.0, "service": 4.5, "road": 4.5,
    "cycleway": 2.5, "footway": 2.0, "pedestrian": 3.0,
    "steps": 2.0, "track": 3.0,
    # Motorsport circuits are mapped as highway=raceway.  They need a useful
    # default because few tracks carry a physical width tag.
    "raceway": 12.0, "busway": 3.5, "bus_guideway": 3.5, "escape": 6.0,
    # Centreline-mapped aviation surfaces. Explicit OSM width tags still win.
    "runway": 45.0, "taxiway": 18.0, "airstrip": 30.0,
    "apron": 30.0, "helipad": 20.0, "heliport": 20.0,
}
DEFAULT_ROAD_CATEGORIES = {
    "major": True, "local": True, "access": True, "active": True, "raceway": True,
}
DEFAULT_AEROWAY_CATEGORIES = {
    "runway": True, "taxiway": True, "apron": True, "helipad": True,
}
DEFAULT_WATERWAY_WIDTHS_M = {
    "river": 12.0, "canal": 8.0, "tidal_channel": 6.0,
    "stream": 3.0, "ditch": 1.5, "drain": 1.0,
}
DEFAULT_WALL_HEIGHTS_M = {"wall": 1.5, "retaining_wall": 1.5, "city_wall": 6.0}
DEFAULT_WALL_WIDTHS_M = {"wall": 0.3, "retaining_wall": 0.5, "city_wall": 1.5}
DEFAULT_BUILDING_HEIGHTS_M = {"house": 5.5, "apartments": 15.0, "commercial": 10.0, "roof": 4.5}
# Real metres: default heights of towers, tanks and monuments mapped
# without a height (building types in typology_heights_m win).
DEFAULT_LANDMARK_HEIGHTS_M = {
    "tower": 25.0, "water_tower": 25.0, "communications_tower": 60.0, "lighthouse": 20.0,
    "chimney": 40.0, "silo": 25.0, "storage_tank": 12.0, "gasometer": 30.0, "monument": 8.0,
}
DEFAULT_BRIDGE_CLEARANCES_M = {"road": 4.5, "railway": 6.0, "water": 2.0, "default": 1.0}
# Land cover: OSM areas sorted into classes (app/services/landcover.py).
# Materials are the user's own: one per filament or colour at hand, each with a
# display colour and a filament slot. Each class is drawn in one of them.
DEFAULT_LANDCOVER_MATERIALS = {
    "woods": {"color": "#3d6b35", "extruder": 0},
    "grass": {"color": "#66c47a", "extruder": 0},
    "field": {"color": "#d6c47e", "extruder": 0},
    "bare": {"color": "#c8b89a", "extruder": 0},
    "urban": {"color": "#bdb6aa", "extruder": 0},
}
# One class per OSM tag value: (class, tag key, label, default material),
# grouped under headings. Within the whole table, earlier classes win where
# areas overlap: the more specific ground (a garden in a park, a pitch in a
# golf course, a wood on farmland) is listed first.
LANDCOVER_CLASS_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str, str], ...]], ...] = (
    ("Sports", (
        ("pitch", "leisure", "Pitch", "grass"),
        ("track", "leisure", "Running or race track", "grass"),
        ("golf_course", "leisure", "Golf course", "grass"),
    )),
    ("Cemeteries", (
        ("grave_yard", "amenity", "Churchyard (grave yard)", "grass"),
        ("cemetery", "landuse", "Cemetery", "grass"),
    )),
    ("Bare ground", (
        ("beach", "natural", "Beach", "bare"),
        ("sand", "natural", "Sand", "bare"),
        ("scree", "natural", "Scree", "bare"),
        ("bare_rock", "natural", "Bare rock", "bare"),
    )),
    ("Woods & scrub", (
        ("wood", "natural", "Wood", "woods"),
        ("forest", "landuse", "Forest", "woods"),
        ("scrub", "natural", "Scrub", "woods"),
        ("heath", "natural", "Heath", "woods"),
    )),
    ("Grass & parks", (
        ("garden", "leisure", "Garden", "grass"),
        ("village_green", "landuse", "Village green", "grass"),
        ("grass", "landuse", "Grass", "grass"),
        ("meadow", "landuse", "Meadow", "grass"),
        ("grassland", "natural", "Grassland", "grass"),
        ("recreation_ground", "landuse", "Recreation ground", "grass"),
        ("park", "leisure", "Park", "grass"),
    )),
    ("Farmland", (
        ("allotments", "landuse", "Allotments", "field"),
        ("orchard", "landuse", "Orchard", "field"),
        ("vineyard", "landuse", "Vineyard", "field"),
        ("farmland", "landuse", "Farmland", "field"),
    )),
    ("Built-up", (
        ("retail", "landuse", "Retail", "urban"),
        ("commercial", "landuse", "Commercial", "urban"),
        ("industrial", "landuse", "Industrial", "urban"),
        ("residential", "landuse", "Residential", "urban"),
    )),
)
# Order of the headings in the settings dialog.
_LANDCOVER_GROUP_ORDER = ("Woods & scrub", "Grass & parks", "Farmland", "Sports",
                          "Cemeteries", "Bare ground", "Built-up")
LANDCOVER_CLASSES = tuple(row for _group, rows in LANDCOVER_CLASS_GROUPS for row in rows)
DEFAULT_LANDCOVER_CLASSES = {name: material for name, _key, _label, material in LANDCOVER_CLASSES}
LANDCOVER_CLASS_LABELS = {name: f"{label} ({key}={name})" for name, key, label, _m in LANDCOVER_CLASSES}
# Names a material cannot take: the class and terrain choices use them.
LANDCOVER_RESERVED_NAMES = {"off", "auto", "plain"}
MAX_LANDCOVER_MATERIALS = 16
DEFAULT_WATER_STRUCTURE_WIDTHS_M = {
    "pier": 3.0, "breakwater": 4.0, "jetty": 3.0, "groyne": 2.0,
    "dyke": 5.0,
}




def _named_values(defaults: dict[str, float], low: float, high: float, what: str):
    def check(values: dict[str, float]) -> dict[str, float]:
        values = {**defaults, **values}
        if any(not name or not (low < value <= high) for name, value in values.items()):
            raise ValueError(f"{what} must be named values between {low:g} and {high:g}")
        return values
    return check


def _f(default, title: str, help: str | None = None, **bounds):
    return Field(default=default, title=title, description=help, **bounds)


def _table(defaults: dict, title: str, help: str | None = None, **extra):
    """A named-value field defaulting to a fresh copy of ``defaults``."""
    return Field(default_factory=lambda: dict(defaults), title=title,
                 description=help, **extra)


class _ProfileSection(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _section(group: str, title: str):
    """Class decorator recording the dialog group and title of a section."""
    def apply(cls):
        cls.model_config = ConfigDict(
            extra="forbid", title=title,
            json_schema_extra={"group": group},
        )
        cls.model_rebuild(force=True)
        return cls
    return apply


# ── The place (real-world metres) ────────────────────────────────────────

@_section("place", "Layers")
class LayerProfile(_ProfileSection):
    terrain: bool = _f(True, "Terrain", "The ground surface from elevation data, and the base under it. Off leaves features standing on a flat plate")
    buildings: bool = _f(True, "Buildings", "Buildings and building parts, raised to their mapped or estimated height, with landmarks such as towers and chimneys")
    roads: bool = _f(True, "Roads", "Roads, paths, squares and aeroways, recessed into the ground")
    water: bool = _f(True, "Water", "Sea, rivers and lakes, recessed below their shores. The three below choose which")
    sea: bool = _f(True, "Sea", "The sea, flat at the sea level, with its coastline")
    rivers: bool = _f(True, "Rivers & streams", "Rivers, canals, streams and ditches, mapped as lines or as water areas")
    lakes: bool = _f(True, "Lakes & reservoirs", "Lakes, ponds and reservoirs, each flat at its own level")
    railways: bool = _f(True, "Railways & tramways", "Railway and tram beds, with their platforms")
    walls: bool = _f(True, "Walls & barriers", "Walls, retaining walls, city walls, fences and hedges. The choices are under Include")
    structures: bool = _f(True, "Water-side structures", "Piers, breakwaters, jetties, groynes and dykes")
    landcover: bool = _f(True, "Land cover", "Woods, parks, fields and other mapped areas in their own materials")


@_section("place", "Terrain & coast")
class TerrainProfile(_ProfileSection):
    elevation_mode: Literal["dem", "flat"] = _f(
        "dem", "Elevation", "Flat ignores elevation data: useful for architectural or site models")
    grid_points: int = _f(
        25_000, "Terrain grid points",
        "Most elevation samples over the patch. Patches up to about 4.7 km a side "
        "get the elevation data's own 30 m spacing within 25 000; beyond, more "
        "points mean finer terrain and a longer build, more so with roads, water "
        "and land cover cut into it", ge=2_500, le=500_000)
    sea_level_offset_m: float = _f(
        0.0, "Sea level", "Height of the flat sea surface relative to the elevation datum", ge=-500, le=500)
    coast_adjust_distance_m: float = _f(
        100.0, "Coastal land adjustment", "Land below sea level within this distance of the sea is raised to it", ge=0, le=2000)
    coast_bank_blend_distance_m: float = _f(
        50.0, "Coastal bank blend", "Banks are eased down to the sea over this distance; 0 disables", ge=0, le=2000)
    breakline_cliffs: bool = _f(True, "Cliffs", "Sharpen the drop at mapped cliffs (natural=cliff)")
    breakline_retaining_walls: bool = _f(
        True, "Retaining walls", "Ground high on one side of a retaining wall and low on the other")
    breakline_embankments: bool = _f(True, "Embankments", "Sharpen the bank at man_made=embankment")
    breakline_earthworks: bool = _f(
        True, "Road and rail earthworks",
        "Roads and railways tagged embankment or cutting: ground flat across the way, sloping to the terrain beside it")
    breakline_reach_m: float = _f(
        30.0, "Breakline reach",
        "How far each side of a line the elevation data is read and reshaped: about one elevation cell, "
        "where the data smears a step", ge=5, le=200)
    earthwork_slope_deg: float = _f(
        34.0, "Earthwork side slope", "Slope of the ground beside an embankment or cutting", gt=5, le=89)


class LandcoverMaterial(_ProfileSection):
    color: str = _f("#709a56", "Colour", pattern=r"^#[0-9a-fA-F]{6}$")
    extruder: int = _f(0, "Filament slot", "0 = slicer default", ge=0, le=16)


@_section("place", "Land cover")
class LandcoverProfile(_ProfileSection):
    materials: dict[str, LandcoverMaterial] = Field(
        default_factory=lambda: {name: LandcoverMaterial(**value)
                                 for name, value in DEFAULT_LANDCOVER_MATERIALS.items()},
        title="Materials",
        description="The materials you print land cover in: one per filament or colour at hand. "
                    "Several can share a filament slot",
        json_schema_extra={"widget": "materials"})
    classes: dict[str, str] = _table(
        DEFAULT_LANDCOVER_CLASSES, "Material by class",
        "The material each kind of area is drawn in; off leaves it as plain terrain",
        json_schema_extra={"keys": LANDCOVER_CLASS_LABELS, "widget": "material_choices",
                           # A list keeps the reading order (the schema sorts dict keys).
                           "groups": [[group, [row[0] for row in rows]] for group, rows in sorted(
                               LANDCOVER_CLASS_GROUPS, key=lambda g: _LANDCOVER_GROUP_ORDER.index(g[0]))]})
    terrain_material: str = _f(
        "auto", "Terrain material",
        "The material of the terrain itself, so its areas need no inset. Auto picks the one "
        "covering most of the visible ground (plain terrain when unmapped ground covers most)",
        json_schema_extra={"widget": "terrain_material"})

    @field_validator("materials")
    @classmethod
    def _materials(cls, values):
        if len(values) > MAX_LANDCOVER_MATERIALS:
            raise ValueError(f"at most {MAX_LANDCOVER_MATERIALS} land-cover materials")
        for name in values:
            if (not name.strip() or len(name) > 32
                    or name.strip().lower() in LANDCOVER_RESERVED_NAMES):
                raise ValueError(f"invalid material name {name!r}")
        return values

    @field_validator("classes", mode="before")
    @classmethod
    def _classes(cls, values):
        values = {**DEFAULT_LANDCOVER_CLASSES, **(values or {})}
        unknown = set(values) - set(DEFAULT_LANDCOVER_CLASSES)
        if unknown:
            raise ValueError(f"unknown land-cover classes: {sorted(unknown)}")
        return values

    @model_validator(mode="after")
    def _references(self):
        names = set(self.materials)
        missing = {value for value in self.classes.values() if value != "off" and value not in names}
        if missing:
            raise ValueError(f"land-cover classes use undefined materials: {sorted(missing)}")
        if self.terrain_material not in names | {"auto", "plain"}:
            raise ValueError(f"terrain material {self.terrain_material!r} is not defined")
        return self


@_section("place", "Roads & transport")
class TransportProfile(_ProfileSection):
    road_categories: dict[str, bool] = _table(
        DEFAULT_ROAD_CATEGORIES, "Road types", "Which kinds of road and path to include", json_schema_extra={"keys": {
            "major": "Motorways & major roads", "local": "Local streets",
            "access": "Service roads & tracks", "active": "Walking & cycling",
            "raceway": "Racetracks"}})
    aeroway_categories: dict[str, bool] = _table(
        DEFAULT_AEROWAY_CATEGORIES, "Aeroway types", "Which airport surfaces to include", json_schema_extra={"keys": {
            "runway": "Runways & airstrips", "taxiway": "Taxiways",
            "apron": "Aprons", "helipad": "Helipads & heliports"}})
    fallback_road_width_m: float = _f(5.0, "Fallback road width", "Used when a road has no width, lane count or class width", gt=0, le=100)
    lane_width_m: float = _f(3.2, "Lane width", "Width per lane when a road is tagged with lanes", gt=0, le=20)
    minimum_lanes_width_m: float = _f(2.5, "Minimum lane-derived width", "A road width worked out from its lane count is never narrower than this", gt=0, le=20)
    road_widths_m: dict[str, float] = _table(DEFAULT_ROAD_WIDTHS_M, "Width by road class", "Width of each road class (OSM highway=*) when the road has no width or lanes tag")
    junction_corner_radius_m: float = _f(4.0, "Junction corner radius", "Curb radius rounding the corners where roads meet; 0 keeps sharp corners", ge=0, le=50)
    width_taper_m_per_m: float = _f(5.0, "Width taper", "Metres of road over which the width changes by one metre, where a way meets a wider way it continues or splits from", ge=0, le=50)
    sidewalks: Literal["osm_only", "infer_tagged", "infer_all", "off"] = _f(
        "infer_tagged", "Sidewalks",
        "Mapped only, also inferred from sidewalk tags, inferred for every street, or none")
    sidewalk_style: Literal["flush", "curb", "raised"] = _f("flush", "Sidewalk style", "Flush keeps sidewalks level with the road; Curb and Raised lift them by the curb reveal (Print › Relief & recesses)")
    default_sidewalk_width_m: float = _f(1.8, "Sidewalk width", "Width of a sidewalk without a mapped width", gt=0, le=20)
    steps: Literal["terrain_following", "omit"] = _f("terrain_following", "Steps", "Follow terrain keeps mapped steps as a path on the ground; Omit leaves them out")
    railway_default_width_m: float = _f(3.2, "Railway bed width", "Bed width of a railway with no width or gauge tag", gt=0, le=100)
    tram_default_width_m: float = _f(2.6, "Tram bed width", "Bed width of a tramway with no width or gauge tag", gt=0, le=100)
    railway_gauge_side_allowance_m: float = _f(1.6, "Bed beyond the gauge", "Added to a tagged gauge to get the bed width", ge=0, le=100)
    railway_minimum_gauge_width_m: float = _f(2.5, "Minimum gauge-derived bed", "A bed worked out from the gauge is never narrower than this", gt=0, le=100)
    rail_platform_default_width_m: float = _f(3.0, "Platform width", "Width of a platform mapped as a line without a width", gt=0, le=100)
    rail_platform_height_m: float = _f(0.55, "Platform height", "How far platforms stand above the rail bed", gt=0, le=5)
    railway_rail_indications: bool = _f(True, "Raised rail indications", "Two raised strips marking the rails on each track")

    _road_widths = field_validator("road_widths_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_ROAD_WIDTHS_M, 0, 100, "road widths")(v or {})))

    @field_validator("road_categories", mode="before")
    @classmethod
    def _road_categories(cls, values):
        return {**DEFAULT_ROAD_CATEGORIES, **(values or {})}

    @field_validator("aeroway_categories", mode="before")
    @classmethod
    def _aeroway_categories(cls, values):
        return {**DEFAULT_AEROWAY_CATEGORIES, **(values or {})}


@_section("place", "Buildings")
class BuildingProfile(_ProfileSection):
    default_building_height_m: float = _f(6.0, "Fallback height", "Used when neither height, levels nor type give one; the roof, if any, sits on top of it", gt=0, le=10000)
    house_floor_height_m: float = _f(2.9, "House floor height", "Height per level (building:levels) of houses", gt=0, le=100)
    default_floor_height_m: float = _f(3.5, "Other floor height", "Height per level (building:levels) of every other building", gt=0, le=100)
    typology_heights_m: dict[str, float] = _table(DEFAULT_BUILDING_HEIGHTS_M, "Height by building type", "Wall height of a building with neither height nor levels, by its building=* type; the roof, if any, sits on top")
    landmark_heights_m: dict[str, float] = _table(
        DEFAULT_LANDMARK_HEIGHTS_M, "Height by landmark type",
        "Towers, chimneys, tanks, silos and monuments mapped without a height. Towers and chimneys mapped "
        "as a single point print as a pin one minimum wall wide")
    light_structures: Literal["solid", "open", "as_mapped"] = _f(
        "as_mapped", "Light structures",
        "Parts mapped above the ground (galleries, colonnade roofs) and building=roof canopies. "
        "Solid fills them down to the ground; open rests them on the parts mapped below, with posts "
        "where nothing is; as mapped leaves them as tagged, possibly floating. Except in solid, a "
        "canopy that touches nothing standing on the ground stands on posts")
    post_spacing_m: float = _f(
        15.0, "Post spacing", "Largest gap between the posts added under a structure with nothing below it",
        ge=2, le=200)
    thicken_thin_parts: bool = _f(
        True, "Thicken thin parts",
        "Parts narrower than the printer's minimum wall are widened to it; slivers left by clipping are dropped")
    roofs: bool = _f(
        True, "Roof shapes",
        "Model roofs from roof:shape and its height, angle and direction tags; without it every roof is flat")
    roof_resolution_mm: float = _f(
        0.6, "Curved roof resolution",
        "Spacing on the print of the rings that approximate domes, cones and hipped roofs on irregular footprints",
        ge=0.1, le=5)
    rebuild_ground: bool = _f(
        True, "Rebuild ground under buildings",
        "The elevation data partly includes buildings; replace it under them with ground interpolated from around them")
    ground_margin_m: float = _f(
        15.0, "Rebuild margin", "Distance around footprints where the elevation data is also replaced", ge=0, le=200)
    level_ground: bool = _f(
        True, "Level ground under buildings", "Flatten the terrain to a pad under each building and blend it into the slope")
    pad_blend_m: float = _f(8.0, "Pad blend", "Distance over which a pad blends into the terrain", ge=0, le=200)
    pad_max_relief_m: float = _f(
        4.0, "Single-floor relief limit",
        "A group of several buildings whose ground varies more than this steps with the terrain; a single building keeps one floor",
        ge=0, le=500)

    _heights = field_validator("typology_heights_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_BUILDING_HEIGHTS_M, 0, 10000, "building heights")(v or {})))
    _landmarks = field_validator("landmark_heights_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_LANDMARK_HEIGHTS_M, 0, 10000, "landmark heights")(v or {})))


@_section("place", "Water")
class WaterProfile(_ProfileSection):
    fallback_waterway_width_m: float = _f(6.0, "Fallback waterway width", "Width of a waterway line whose type has no width below and that has no width tag", gt=0, le=5000)
    waterway_widths_m: dict[str, float] = _table(DEFAULT_WATERWAY_WIDTHS_M, "Width by waterway type", "Width of each waterway type (OSM waterway=*) when it has no width tag")
    river_profile: Literal["monotone", "terrain"] = _f(
        "monotone", "River levels",
        "Never flowing uphill fits one level along each river that never rises downstream (equal where rivers meet, "
        "and at lakes and the sea) and sets the ground to it; following the terrain keeps the elevation data as it is")
    river_bank_blend_m: float = _f(
        20.0, "River bank blend", "Distance over which the banks are eased to the river level", ge=0, le=500)

    _widths = field_validator("waterway_widths_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_WATERWAY_WIDTHS_M, 0, 5000, "waterway widths")(v or {})))


@_section("place", "Bridges")
class BridgeProfile(_ProfileSection):
    deck_thickness_m: float = _f(0.4, "Deck thickness", "Thickness of a bridge deck below the road or track it carries", gt=0, le=100)
    road_ramp_grade_pct: float = _f(8.0, "Road ramp grade", "Steepest rise of a road onto a bridge, in percent; ramps continue onto the approach roads when the bridge is too short", gt=0, le=100)
    railway_ramp_grade_pct: float = _f(4.0, "Railway ramp grade", "Steepest rise of a railway onto a bridge, in percent", gt=0, le=100)
    below: Literal["open", "solid_on_land", "solid_everywhere", "ground"] = _f(
        "open", "Below bridges",
        "Open stands every deck on piers. Solid on land fills road bridges down to the ground, "
        "open over water and railways. Solid everywhere fills every road and railway bridge down "
        "to the ground, over water and railways too, burying what passes below. At ground level "
        "draws road bridges on the ground, except over water or a railway")
    pier_spacing_m: float = _f(30.0, "Pier spacing", "Distance between generated piers under open bridges", ge=5, le=500)
    pier_thickness_m: float = _f(1.5, "Pier thickness", "Along the bridge; never thinner than the printer's minimum wall", gt=0, le=50)
    abutments: bool = _f(True, "Abutments", "Solid blocks under the ends of open bridges, where they meet the ground")
    abutment_depth_m: float = _f(2.0, "Abutment depth", "Length of each abutment along the bridge", gt=0, le=20)
    mapped_supports: bool = _f(True, "Mapped supports", "Piers mapped as bridge:support")
    support_diameter_m: float = _f(1.0, "Support diameter", "Diameter of the piers drawn at mapped bridge supports", gt=0, le=20)
    clearance_m: dict[str, float] = _table(DEFAULT_BRIDGE_CLEARANCES_M, "Clearance by what passes below", "Least height between a bridge deck and what passes below it: a road, a railway, water, or anything else (default)")

    @field_validator("clearance_m", mode="before")
    @classmethod
    def _clearances(cls, values):
        values = {**DEFAULT_BRIDGE_CLEARANCES_M, **(values or {})}
        if any(value < 0 or value > 1000 for value in values.values()):
            raise ValueError("bridge clearances must be between 0 and 1000 m")
        return values


@_section("place", "Tunnels & culverts")
class TunnelProfile(_ProfileSection):
    road_portals: bool = _f(True, "Road tunnel entrances", "A headwall with an opening where a road tunnel meets the surface")
    pedestrian_portals: bool = _f(True, "Footpath tunnel entrances", "A headwall with an opening where a footpath or cycleway tunnel meets the surface")
    railway_portals: bool = _f(True, "Railway tunnel entrances", "A headwall with an opening where a railway tunnel meets the surface")
    culvert_portals: bool = _f(True, "Culvert entrances", "Where rivers and streams pass under")
    road_clear_height_m: float = _f(4.5, "Road clear height", "Height of the opening of a road tunnel", gt=0, le=100)
    pedestrian_clear_height_m: float = _f(2.5, "Footpath clear height", "Height of the opening of a footpath tunnel", gt=0, le=100)
    railway_clear_height_m: float = _f(6.0, "Railway clear height", "Height of the opening of a railway tunnel", gt=0, le=100)
    side_clearance_m: float = _f(0.5, "Side clearance", "Beside the road or track, in the opening", ge=0, le=20)
    side_frame_m: float = _f(1.0, "Pier width", "Width of the headwall on each side of the opening; never thinner than the minimum wall", gt=0, le=20)
    top_frame_m: float = _f(1.0, "Lintel height", "Headwall above the opening", gt=0, le=20)
    headwall_thickness_m: float = _f(1.0, "Headwall thickness", "Depth of the headwall along the tunnel", gt=0, le=20)
    foundation_embed_m: float = _f(0.25, "Foundation embedding", "How far the headwall reaches below the ground, so it does not float on uneven terrain", ge=0, le=20)
    cover_search_m: float = _f(
        40.0, "Hillside search", "How far into the tunnel to look for the slope it enters; "
        "no portal on flat ground", gt=0, le=500)
    backfill: bool = _f(True, "Fill the slope above portals", "Where the terrain is too coarse to reach the headwall")
    culvert_clear_height_m: float = _f(1.0, "Culvert clear height", "At least; wide culverts are half as high as wide", gt=0, le=20)
    culvert_frame_m: float = _f(0.3, "Culvert frame", "Thickness of the frame around a culvert opening", gt=0, le=10)


@_section("place", "Water-side structures")
class StructureProfile(_ProfileSection):
    default_water_structure_height_m: float = _f(1.0, "Height above water", "How far a pier, breakwater or jetty stands above the water when it has no height tag", gt=0, le=1000)
    water_structure_widths_m: dict[str, float] = _table(DEFAULT_WATER_STRUCTURE_WIDTHS_M, "Width by structure type", "Width of a structure mapped as a line, by type, when it has no width tag")

    _widths = field_validator("water_structure_widths_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_WATER_STRUCTURE_WIDTHS_M, 0, 1000, "water-structure widths")(v or {})))


@_section("place", "Walls & barriers")
class BarrierProfile(_ProfileSection):
    walls: bool = _f(True, "Walls", "Freestanding walls and city walls")
    retaining_walls: bool = _f(True, "Retaining walls", "Walls holding up ground on one side")
    fences: Literal["off", "symbolic"] = _f("off", "Fences", "Symbolic: drawn at the size below, wider than real fences")
    hedges: Literal["off", "symbolic"] = _f("off", "Hedges", "Symbolic: drawn at the size below, wider than real hedges")
    fence_height_m: float = _f(1.2, "Fence height", "Height of a fence without a height tag", gt=0, le=100)
    fence_width_m: float = _f(0.15, "Fence width", "Width a fence is drawn at; widened to the minimum wall when thinner on the print", gt=0, le=20)
    hedge_height_m: float = _f(1.2, "Hedge height", "Height of a hedge without a height tag", gt=0, le=100)
    hedge_width_m: float = _f(0.6, "Hedge width", "Width of a hedge without a width tag; widened to the minimum wall when thinner on the print", gt=0, le=20)
    wall_heights_m: dict[str, float] = _table(DEFAULT_WALL_HEIGHTS_M, "Height by wall type", "Height of a wall without a height tag, by wall type")
    wall_widths_m: dict[str, float] = _table(DEFAULT_WALL_WIDTHS_M, "Width by wall type", "Width of a wall without a width tag, by wall type")

    _heights = field_validator("wall_heights_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_WALL_HEIGHTS_M, 0, 1000, "wall heights")(v or {})))
    _widths = field_validator("wall_widths_m", mode="before")(
        classmethod(lambda cls, v: _named_values(DEFAULT_WALL_WIDTHS_M, 0, 1000, "wall widths")(v or {})))


# ── The print (printed millimetres) ──────────────────────────────────────

RESIN_MINIMUM_WALL_MM = 0.4
RESIN_LINE_PIXELS = 4
# Machine values the settings dialog swaps in when the technology changes
# (the nozzle and pixel size are kept: each applies to one technology only).
# Resin: a common 10" class MSLA printer.
PRINTER_PRESETS = {
    "fdm": {"layer_height_mm": 0.2, "bed_width_mm": 256.0, "bed_depth_mm": 256.0,
            "bed_height_mm": 256.0},
    "resin": {"layer_height_mm": 0.05, "bed_width_mm": 218.0, "bed_depth_mm": 122.0,
              "bed_height_mm": 220.0},
}
RESIN_PRINTER = {"technology": "resin", "pixel_size_mm": 0.05, **PRINTER_PRESETS["resin"]}

@_section("print", "Scale")
class ScaleProfile(_ProfileSection):
    default_denominator: int = _f(
        5000, "Default scale 1 :",
        "The scale a patch takes when this profile is chosen or a new area is drawn; "
        "each patch can then set and save its own", ge=1, le=10_000_000)


@_section("print", "Printer")
class PrinterProfile(_ProfileSection):
    technology: Literal["fdm", "resin"] = _f(
        "fdm", "Technology",
        "Filament (FDM) or resin (MSLA/DLP). Sets which machine values apply and how the "
        "printable minimums are derived; changing it here loads typical layer and bed values",
        json_schema_extra={"presets": PRINTER_PRESETS})
    nozzle_mm: float = _f(0.4, "Nozzle diameter", "FDM only", gt=0, le=2)
    filament_slots: int = _f(
        1, "Filament slots",
        "FDM only: how many filaments the printer holds (extruders, AMS or tool-changer slots). "
        "Fewer slots move parts assigned past the last one back to the slicer default", ge=1, le=16,
        json_schema_extra={"widget": "slot_count"})
    pixel_size_mm: float = _f(
        0.05, "Pixel size", "Resin only: the XY resolution of the screen or projector", gt=0, le=1)
    layer_height_mm: float = _f(PRINTER_PRESETS["fdm"]["layer_height_mm"], "Layer height", "The printing layer height. Reliefs thinner than this may not show; it is the default minimum relief", gt=0, le=1)
    bed_width_mm: float = _f(PRINTER_PRESETS["fdm"]["bed_width_mm"], "Bed width", "Usable bed width, for the bed-fit check and for splitting into tiles", gt=0, le=2000)
    bed_depth_mm: float = _f(PRINTER_PRESETS["fdm"]["bed_depth_mm"], "Bed depth", "Usable bed depth, for the bed-fit check and for splitting into tiles", gt=0, le=2000)
    bed_height_mm: float = _f(PRINTER_PRESETS["fdm"]["bed_height_mm"], "Build height", "Usable build height. For reference: the bed-fit check uses only width and depth", gt=0, le=2000)
    minimum_wall_mm: float | None = _f(
        None, "Minimum wall",
        "Thinnest printable feature; empty = twice the nozzle (FDM) or 0.4 mm (resin)", gt=0, le=20)
    minimum_relief_mm: float | None = _f(
        None, "Minimum relief", "Smallest visible step; empty = one layer height", gt=0, le=20)

    def is_resin(self) -> bool:
        return self.technology == "resin"

    def effective_minimum_wall_mm(self) -> float:
        if self.minimum_wall_mm:
            return self.minimum_wall_mm
        # Resin walls are limited by peel forces, not by the pixel size.
        return RESIN_MINIMUM_WALL_MM if self.is_resin() else 2.0 * self.nozzle_mm

    def minimum_line_mm(self) -> float:
        """Narrowest raised line (rail indications, label strokes)."""
        return RESIN_LINE_PIXELS * self.pixel_size_mm if self.is_resin() else self.nozzle_mm

    def effective_minimum_relief_mm(self) -> float:
        return self.minimum_relief_mm or self.layer_height_mm


@_section("print", "Base")
class BaseProfile(_ProfileSection):
    thickness_mm: float = _f(
        3.0, "Base thickness", "Material below the lowest point of the terrain", gt=0, le=200)
    insert_depth_mode: Literal["bottom", "fixed", "flat_fixed"] = _f(
        "fixed", "Feature depth",
        "How deep roads, rail and water go: to the model bottom, a fixed depth "
        "following the surface, or a fixed depth with a flat underside")
    insert_depth_mm: float = _f(1.0, "Depth", "How far below the surface roads, railways and water reach", gt=0, le=200)
    flat_segment_rise_mm: float = _f(
        2.0, "Segment rise",
        "With a flat underside, how far the ground under a piece may climb before "
        "the piece is cut, each part with its own underside; 0 keeps one piece",
        ge=0, le=50)
    edge: Literal["straight", "bottom_chamfer"] = _f(
        "straight", "Edge", "A bottom chamfer offsets the first-layer squish (FDM) or the burn-in layers (resin): the elephant's foot")
    chamfer_mm: float = _f(0.6, "Chamfer size", "Width and height of the chamfer along the bottom edge", gt=0, le=10)
    hollow: bool = _f(
        False, "Hollow base",
        "Removes material under the terrain, open at the bottom. Mostly useful for resin "
        "printing; FDM slicers already use sparse infill")
    hollow_wall_mm: float = _f(2.0, "Shell thickness", "Thickness of the shell left around the cavity, at the sides and under the surface", gt=0.4, le=20)
    vents: bool = _f(
        False, "Vent channels",
        "Channels from the cavity out through the shell at the bottom, so a resin print "
        "standing on the build plate does not seal the cavity into a suction cup and drains")
    vent_size_mm: float = _f(3.0, "Vent size", "Width and height of each channel", ge=1, le=20)


@_section("print", "Relief & recesses")
class ReliefProfile(_ProfileSection):
    vertical_exaggeration: float = _f(
        1.0, "Vertical exaggeration",
        "Multiplies terrain heights above sea level; buildings and recesses keep their size",
        ge=0.1, le=20)
    road_recess_mm: float = _f(0.4, "Road recess", "Depth of road surfaces below the ground", ge=-20, le=20)
    sidewalk_curb_reveal_mm: float = _f(0.2, "Curb reveal", "How far sidewalks stand above the road", ge=0, le=20)
    railway_recess_mm: float = _f(-0.2, "Railway recess", "Negative values raise the rail bed", ge=-20, le=20)
    still_water_recess_mm: float = _f(0.6, "Still-water recess", "Sea and lakes below the shore", ge=-20, le=20)
    flowing_water_recess_mm: float = _f(0.6, "Flowing-water recess", "Rivers and streams below their banks", ge=-20, le=20)
    water_structure_recess_mm: float = _f(0.6, "Structure embedding in water", "How far piers and other water-side structures reach below the water surface", ge=0, le=20)
    landcover_thickness_mm: float = _f(
        0.6, "Land-cover thickness",
        "How deep land-cover parts go into the terrain; about three layers", ge=0.1, le=10)
    rail_indication_width_mm: float = _f(0.4, "Rail indication width", "Width of each raised rail strip", gt=0, le=5)
    rail_indication_relief_mm: float = _f(0.2, "Rail indication height", "How far each rail strip stands above the rail bed", gt=0, le=5)


_THIN_LINES = Literal["literal", "exaggerate", "omit"]


@_section("print", "Generalisation")
class GeneralisationProfile(_ProfileSection):
    """What happens to features narrower than the printer's minimum wall."""
    roads: _THIN_LINES = _f(
        "literal", "Thin roads and paths",
        "Roads, paths and aeroways narrower than the minimum wall: kept as mapped, "
        "widened to it, or left out")
    railways: _THIN_LINES = _f("literal", "Thin railways", "Railways narrower than the minimum wall: kept as mapped, widened to it, or left out")
    waterways: _THIN_LINES = _f("literal", "Thin rivers and streams", "Rivers and streams drawn as lines, narrower than the minimum wall: kept as mapped, widened to it, or left out")
    minor_waterways_up_to: int = _f(
        25_000, "Streams, ditches and drains up to 1:",
        "At smaller scales they are left out (rivers and canals stay): on a large "
        "area they are thousands of lines too thin to print, and the longest part "
        "of the build", ge=1_000, le=10_000_000)
    walls: _THIN_LINES = _f(
        "literal", "Thin walls",
        "Fences and hedges are always widened to the minimum wall")
    areas: Literal["literal", "trim"] = _f(
        "trim", "Thin areas",
        "Water, land cover, water-side structures and road areas: trim fills holes "
        "and drops parts narrower than the minimum wall")


@_section("print", "Frame & labels")
class LabelProfile(_ProfileSection):
    frame_width_mm: float = _f(0.0, "Frame width", "Border around the model at base height; 0 = none", ge=0, le=50)
    title: bool = _f(False, "Title", "The patch title (or its name when the title is empty), embossed on the front band")
    coordinates: bool = _f(False, "Coordinates", "The latitude and longitude of the patch centre, on the label band")
    scale_bar: bool = _f(False, "Scale bar", "A length reference bar")
    scale_ratio: bool = _f(False, "Scale ratio", "The scale as text, e.g. 1:5 000; beside the bar when both are on")
    north_arrow: bool = _f(False, "North arrow", "An arrow pointing north, turned with the patch rotation")
    text_height_mm: float = _f(5.0, "Text height", "Height of the title letters; the coordinates are smaller and the marks larger in proportion", ge=2, le=30)
    emboss_mm: float = _f(0.6, "Emboss height", "How far the labels stand out of the band", gt=0, le=5)

    def any_label(self) -> bool:
        return self.title or self.coordinates or self.scale_bar or self.scale_ratio or self.north_arrow


@_section("print", "Tiles")
class TilingProfile(_ProfileSection):
    join: Literal["none", "butt", "pins", "dovetails"] = _f(
        "none", "Split when larger than the bed",
        "None exports one piece; otherwise the model is split into tiles joined as chosen "
        "and downloaded as a zip")
    margin_mm: float = _f(5.0, "Bed margin", "Kept free around each tile on the bed", ge=0, le=50)
    seam_margin_mm: float = _f(
        5.0, "Seam margin",
        "An object crossing a seam that lies within this distance of it stays whole on one "
        "tile, the seam bending around it; larger objects are cut straight. 0 cuts all straight",
        ge=0, le=30)
    pin_clearance_mm: float = _f(
        0.2, "Pin clearance", "Added to the pin diameter for the holes (diametral)", ge=0, le=1)
    dovetail_clearance_mm: float = _f(
        0.15, "Dovetail clearance", "Gap on every side between a tab and its slot, and above the tab",
        ge=0, le=1)
    pin_diameter_mm: float = _f(3.0, "Pin diameter", "Diameter of the separate alignment pins; print them along with the tiles", gt=0.5, le=20)
    pin_length_mm: float = _f(10.0, "Pin length", "Length of each alignment pin, half in each tile", gt=1, le=60)
    dovetail_mm: float = _f(8.0, "Dovetail size", "Size of the dovetail tabs along each seam", gt=2, le=40)


DEFAULT_PART_COLORS = {
    "terrain": "#709a56", "road": "#787878", "sidewalk": "#aeaeae", "bridge": "#5c5c5c",
    "railway": "#574a42", "water": "#3791cd", "building": "#cc8f4c", "wall": "#9e988c",
    "structure": "#507e75", "frame": "#d2cdbe", "label": "#2f2f2f",
}
DEFAULT_PART_EXTRUDERS = {name: 0 for name in DEFAULT_PART_COLORS}


@_section("print", "Output & assembly")
class OutputProfile(_ProfileSection):
    assembly_mode: Literal["separate_semantic_solids", "single_watertight_solid"] = _f(
        "separate_semantic_solids", "Parts",
        "Separate coloured parts that fit together, or one merged watertight solid")
    assembly_gap_enabled: bool = _f(
        False, "Assembly gap",
        "Clearance so parts printed separately on one filament fit together (slower); "
        "not needed when the parts print together in several filaments")
    assembly_horizontal_gap_mm: float = _f(0.15, "Horizontal gap", "Clearance beside parts that fit into one another", ge=0, le=2)
    assembly_vertical_gap_mm: float = _f(0.05, "Vertical gap", "Clearance under parts that rest in a recess", ge=0, le=2)
    part_colors: dict[str, str] = _table(
        DEFAULT_PART_COLORS, "Part colours", "Display colours written to 3MF")
    part_extruders: dict[str, int] = _table(
        DEFAULT_PART_EXTRUDERS, "Filament by part",
        "The filament slot each part prints in, read from 3MF by OrcaSlicer and Bambu Studio; "
        "Default leaves it to the slicer",
        json_schema_extra={"widget": "filament_slots"})

    @field_validator("part_colors", mode="before")
    @classmethod
    def _colors(cls, values):
        import re
        values = {**DEFAULT_PART_COLORS, **(values or {})}
        if any(not re.fullmatch(r"#[0-9a-fA-F]{6}", v) for v in values.values()):
            raise ValueError("part colours must be #rrggbb")
        return {k: v.lower() for k, v in values.items() if k in DEFAULT_PART_COLORS}

    @field_validator("part_extruders", mode="before")
    @classmethod
    def _extruders(cls, values):
        values = {**DEFAULT_PART_EXTRUDERS, **(values or {})}
        if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 16 for v in values.values()):
            raise ValueError("filament slots must be whole numbers from 0 to 16")
        return {k: v for k, v in values.items() if k in DEFAULT_PART_EXTRUDERS}


# ── Mesher input ─────────────────────────────────────────────────────
# Tables of the neutral settings where the profile's own defaults differ.
NEUTRAL_ROAD_WIDTHS_M = {
    "motorway": 12.0, "motorway_link": 5.0, "trunk": 10.0, "trunk_link": 5.0,
    "primary": 8.0, "primary_link": 5.0, "secondary": 7.0, "secondary_link": 5.0,
    "tertiary": 6.0, "tertiary_link": 4.5, "unclassified": 5.5, "residential": 5.5,
    "living_street": 5.0, "service": 4.5, "road": 4.5, "cycleway": 2.5,
    "footway": 2.0, "pedestrian": 3.0, "steps": 2.0, "track": 3.0,
    "runway": 45.0, "taxiway": 18.0, "airstrip": 30.0, "apron": 30.0,
    "helipad": 20.0, "heliport": 20.0,
}
NEUTRAL_TYPOLOGY_HEIGHTS_M = {"house": 5.5, "apartments": 15.0, "commercial": 10.0}


@dataclass(frozen=True)
class MeshSettings:
    """Everything the mesher reads from a profile, in world metres (``_m``)
    unless the name says ``_mm``; :meth:`RenderProfile.mesh_settings` fills
    every field.

    The defaults are neutral values for tests and helpers called without a
    profile, not the profile's defaults. ``None`` means the reader decides
    (e.g. the minimum wall derived from the scale). ``sea_datum_applied_m``
    and ``landcover_insets`` are set while building (``dataclasses.replace``).
    """

    road_widths_m: dict = field(default_factory=lambda: dict(NEUTRAL_ROAD_WIDTHS_M))
    fallback_road_width_m: float = 5.0
    lane_width_m: float = 3.2
    minimum_lanes_width_m: float = 2.5
    railway_default_width_m: float = 3.2
    tram_default_width_m: float = 2.6
    railway_gauge_side_allowance_m: float = 1.6
    railway_minimum_gauge_width_m: float = 2.5
    rail_platform_default_width_m: float = 3.0
    rail_platform_height_m: float = 0.55
    railway_rail_indications: bool = True
    railway_rail_width_m: float = 0.16
    landcover_depth_m: float | None = None
    flat_segment_rise_m: float = 0.0
    generalise_roads: str = "literal"
    generalise_railways: str = "literal"
    generalise_waterways: str = "literal"
    generalise_walls: str = "literal"
    generalise_areas: str = "literal"
    railway_rail_relief_m: float = 0.18
    sidewalks: str = "infer_tagged"
    sidewalk_style: str | None = None
    default_sidewalk_width_m: float = 1.8
    junction_corner_radius_m: float = 4.0
    road_width_taper_m_per_m: float = 5.0
    sidewalk_curb_reveal_m: float = 0.12
    steps: str = "terrain_following"
    waterway_widths_m: dict | None = None
    fallback_waterway_width_m: float = 6.0
    road_recess_m: float = 0.5
    railway_offset_m: float = -0.5
    still_water_recess_m: float = 1.0
    flowing_water_recess_m: float = 1.0
    river_profile: str = "monotone"
    breaklines_cliffs: bool = True
    breaklines_retaining_walls: bool = True
    breaklines_embankments: bool = True
    breaklines_earthworks: bool = True
    breakline_reach_m: float = 30.0
    earthwork_slope_deg: float = 34.0
    river_bank_blend_m: float = 20.0
    sea_level_offset_m: float = 0.0
    coast_adjust_distance_m: float = 100.0
    coast_bank_blend_distance_m: float = 50.0
    wall_heights_m: dict = field(default_factory=lambda: dict(DEFAULT_WALL_HEIGHTS_M))
    wall_widths_m: dict = field(default_factory=lambda: dict(DEFAULT_WALL_WIDTHS_M))
    walls: bool = True
    retaining_walls: bool = True
    fences: str = "off"
    hedges: str = "off"
    fence_height_m: float = 1.2
    fence_width_m: float = 0.15
    hedge_height_m: float = 1.2
    hedge_width_m: float = 0.6
    default_building_height_m: float = 6.0
    house_floor_height_m: float = 2.9
    default_floor_height_m: float = 3.5
    typology_heights_m: dict = field(default_factory=lambda: dict(NEUTRAL_TYPOLOGY_HEIGHTS_M))
    landmark_heights_m: dict = field(default_factory=lambda: dict(DEFAULT_LANDMARK_HEIGHTS_M))
    building_light_structures: str = "as_mapped"
    building_post_spacing_m: float = 15.0
    building_thicken_thin_parts: bool = True
    building_roofs: bool = True
    building_roof_resolution_mm: float = 0.6
    building_rebuild_ground: bool = True
    building_ground_margin_m: float = 15.0
    building_level_ground: bool = True
    building_pad_blend_m: float = 8.0
    building_pad_max_relief_m: float = 4.0
    vertical_exaggeration: float = 1.0
    bridge_deck_thickness_m: float = 0.4
    bridge_road_ramp_grade: float = 0.08
    bridge_railway_ramp_grade: float = 0.04
    bridge_below: str = "open"
    bridge_pier_spacing_m: float = 30.0
    bridge_pier_thickness_m: float = 1.5
    bridge_abutments: bool = True
    bridge_abutment_depth_m: float = 2.0
    bridge_mapped_supports: bool = True
    bridge_support_diameter_m: float = 1.0
    bridge_clearance_m: dict | None = None
    tunnel_road_portals: bool = True
    tunnel_pedestrian_portals: bool = True
    tunnel_railway_portals: bool = True
    tunnel_culvert_portals: bool = True
    tunnel_road_clear_height_m: float = 4.5
    tunnel_pedestrian_clear_height_m: float = 2.5
    tunnel_railway_clear_height_m: float = 6.0
    tunnel_side_clearance_m: float = 0.5
    tunnel_side_frame_m: float = 1.0
    tunnel_top_frame_m: float = 1.0
    tunnel_headwall_thickness_m: float = 1.0
    tunnel_foundation_embed_m: float = 0.25
    tunnel_cover_search_m: float = 40.0
    tunnel_backfill: bool = True
    culvert_clear_height_m: float = 1.0
    culvert_frame_m: float = 0.3
    water_structure_widths_m: dict = field(default_factory=lambda: dict(DEFAULT_WATER_STRUCTURE_WIDTHS_M))
    default_water_structure_height_m: float = 1.0
    water_structure_water_recess_m: float = 1.0
    assembly_mode: str = "separate_semantic_solids"
    assembly_horizontal_gap_mm: float = 0.0
    assembly_vertical_gap_mm: float = 0.0
    minimum_wall_mm: float | None = None
    base_thickness_m: float | None = None
    minimum_subsurface_m: float = 1.0
    minimum_wall_m: float | None = None
    raised_surface_cell_m: float = 4.0
    road_height_transition_length_m: float = 3.0
    road_width_transition_length_m: float = 3.0
    transport_profile_spacing_m: float = 0.0
    sea_datum_applied_m: float | None = None
    landcover_insets: dict | None = None


NEUTRAL_SETTINGS = MeshSettings()


class RenderProfile(_ProfileSection):
    """Portable rendering-policy document (schema version 2)."""

    schema_version: Literal[2] = PROFILE_SCHEMA_VERSION
    name: str = Field(default="Default", min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    layers: LayerProfile = Field(default_factory=LayerProfile)
    terrain: TerrainProfile = Field(default_factory=TerrainProfile)
    landcover: LandcoverProfile = Field(default_factory=LandcoverProfile)
    transport: TransportProfile = Field(default_factory=TransportProfile)
    buildings: BuildingProfile = Field(default_factory=BuildingProfile)
    water: WaterProfile = Field(default_factory=WaterProfile)
    bridges: BridgeProfile = Field(default_factory=BridgeProfile)
    tunnels: TunnelProfile = Field(default_factory=TunnelProfile)
    structures: StructureProfile = Field(default_factory=StructureProfile)
    barriers: BarrierProfile = Field(default_factory=BarrierProfile)
    scale: ScaleProfile = Field(default_factory=ScaleProfile)
    printer: PrinterProfile = Field(default_factory=PrinterProfile)
    base: BaseProfile = Field(default_factory=BaseProfile)
    relief: ReliefProfile = Field(default_factory=ReliefProfile)
    generalisation: GeneralisationProfile = Field(default_factory=GeneralisationProfile)
    labels: LabelProfile = Field(default_factory=LabelProfile)
    tiling: TilingProfile = Field(default_factory=TilingProfile)
    output: OutputProfile = Field(default_factory=OutputProfile)

    @model_validator(mode="before")
    @classmethod
    def _check_version(cls, data):
        if isinstance(data, dict) and data.get("schema_version", 2) != 2:
            raise ValueError(
                f"profile schema_version {data.get('schema_version')!r} is not "
                "supported; this version of PrintPatch 3D reads version 2"
            )
        return data

    @model_validator(mode="after")
    def _slots_in_range(self):
        # Parts and materials assigned past the last filament slot fall back to the default.
        slots = self.printer.filament_slots
        self.output.part_extruders = {k: v if v <= slots else 0 for k, v in self.output.part_extruders.items()}
        for material in self.landcover.materials.values():
            if material.extruder > slots:
                material.extruder = 0
        return self

    def mesh_settings(self, mm_per_m: float = 1.0) -> MeshSettings:
        """Flatten the profile into the mesher's world-metre inputs.

        Print values (mm) are converted with ``mm_per_m``; minimums stay in mm
        because the mesher converts those itself.
        """
        to_m = 1.0 / float(mm_per_m)
        t, w, b, br, tu = self.transport, self.water, self.buildings, self.bridges, self.tunnels
        relief, gaps = self.relief, self.output
        return MeshSettings(**{
            "road_widths_m": t.road_widths_m,
            "fallback_road_width_m": t.fallback_road_width_m,
            "lane_width_m": t.lane_width_m,
            "minimum_lanes_width_m": t.minimum_lanes_width_m,
            "railway_default_width_m": t.railway_default_width_m,
            "tram_default_width_m": t.tram_default_width_m,
            "railway_gauge_side_allowance_m": t.railway_gauge_side_allowance_m,
            "railway_minimum_gauge_width_m": t.railway_minimum_gauge_width_m,
            "rail_platform_default_width_m": t.rail_platform_default_width_m,
            "rail_platform_height_m": t.rail_platform_height_m,
            "railway_rail_indications": t.railway_rail_indications,
            "railway_rail_width_m": relief.rail_indication_width_mm * to_m,
            "landcover_depth_m": relief.landcover_thickness_mm * to_m,
            "flat_segment_rise_m": self.base.flat_segment_rise_mm * to_m,
            "generalise_roads": self.generalisation.roads,
            "generalise_railways": self.generalisation.railways,
            "generalise_waterways": self.generalisation.waterways,
            "generalise_walls": self.generalisation.walls,
            "generalise_areas": self.generalisation.areas,
            "railway_rail_relief_m": relief.rail_indication_relief_mm * to_m,
            "sidewalks": t.sidewalks,
            "sidewalk_style": t.sidewalk_style,
            "default_sidewalk_width_m": t.default_sidewalk_width_m,
            "junction_corner_radius_m": t.junction_corner_radius_m,
            "road_width_taper_m_per_m": t.width_taper_m_per_m,
            "sidewalk_curb_reveal_m": relief.sidewalk_curb_reveal_mm * to_m,
            "steps": t.steps,
            "waterway_widths_m": w.waterway_widths_m,
            "fallback_waterway_width_m": w.fallback_waterway_width_m,
            "road_recess_m": relief.road_recess_mm * to_m,
            "railway_offset_m": relief.railway_recess_mm * to_m,
            "still_water_recess_m": relief.still_water_recess_mm * to_m,
            "flowing_water_recess_m": relief.flowing_water_recess_mm * to_m,
            "river_profile": self.water.river_profile,
            "breaklines_cliffs": self.terrain.breakline_cliffs,
            "breaklines_retaining_walls": self.terrain.breakline_retaining_walls,
            "breaklines_embankments": self.terrain.breakline_embankments,
            "breaklines_earthworks": self.terrain.breakline_earthworks,
            "breakline_reach_m": self.terrain.breakline_reach_m,
            "earthwork_slope_deg": self.terrain.earthwork_slope_deg,
            "river_bank_blend_m": self.water.river_bank_blend_m,
            "sea_level_offset_m": self.terrain.sea_level_offset_m,
            "coast_adjust_distance_m": self.terrain.coast_adjust_distance_m,
            "coast_bank_blend_distance_m": self.terrain.coast_bank_blend_distance_m,
            "wall_heights_m": self.barriers.wall_heights_m,
            "wall_widths_m": self.barriers.wall_widths_m,
            "walls": self.barriers.walls,
            "retaining_walls": self.barriers.retaining_walls,
            "fences": self.barriers.fences,
            "hedges": self.barriers.hedges,
            "fence_height_m": self.barriers.fence_height_m,
            "fence_width_m": self.barriers.fence_width_m,
            "hedge_height_m": self.barriers.hedge_height_m,
            "hedge_width_m": self.barriers.hedge_width_m,
            "default_building_height_m": b.default_building_height_m,
            "house_floor_height_m": b.house_floor_height_m,
            "default_floor_height_m": b.default_floor_height_m,
            "typology_heights_m": b.typology_heights_m,
            "landmark_heights_m": b.landmark_heights_m,
            "building_light_structures": b.light_structures,
            "building_post_spacing_m": b.post_spacing_m,
            "building_thicken_thin_parts": b.thicken_thin_parts,
            "building_roofs": b.roofs,
            "building_roof_resolution_mm": b.roof_resolution_mm,
            "building_rebuild_ground": b.rebuild_ground,
            "building_ground_margin_m": b.ground_margin_m,
            "building_level_ground": b.level_ground,
            "building_pad_blend_m": b.pad_blend_m,
            "building_pad_max_relief_m": b.pad_max_relief_m,
            "vertical_exaggeration": relief.vertical_exaggeration,
            "bridge_deck_thickness_m": br.deck_thickness_m,
            "bridge_road_ramp_grade": br.road_ramp_grade_pct / 100.0,
            "bridge_railway_ramp_grade": br.railway_ramp_grade_pct / 100.0,
            "bridge_below": br.below,
            "bridge_pier_spacing_m": br.pier_spacing_m,
            "bridge_pier_thickness_m": br.pier_thickness_m,
            "bridge_abutments": br.abutments,
            "bridge_abutment_depth_m": br.abutment_depth_m,
            "bridge_mapped_supports": br.mapped_supports,
            "bridge_support_diameter_m": br.support_diameter_m,
            "bridge_clearance_m": br.clearance_m,
            "tunnel_road_portals": tu.road_portals,
            "tunnel_pedestrian_portals": tu.pedestrian_portals,
            "tunnel_railway_portals": tu.railway_portals,
            "tunnel_culvert_portals": tu.culvert_portals,
            "tunnel_road_clear_height_m": tu.road_clear_height_m,
            "tunnel_pedestrian_clear_height_m": tu.pedestrian_clear_height_m,
            "tunnel_railway_clear_height_m": tu.railway_clear_height_m,
            "tunnel_side_clearance_m": tu.side_clearance_m,
            "tunnel_side_frame_m": tu.side_frame_m,
            "tunnel_top_frame_m": tu.top_frame_m,
            "tunnel_headwall_thickness_m": tu.headwall_thickness_m,
            "tunnel_foundation_embed_m": tu.foundation_embed_m,
            "tunnel_cover_search_m": tu.cover_search_m,
            "tunnel_backfill": tu.backfill,
            "culvert_clear_height_m": tu.culvert_clear_height_m,
            "culvert_frame_m": tu.culvert_frame_m,
            "water_structure_widths_m": self.structures.water_structure_widths_m,
            "default_water_structure_height_m": self.structures.default_water_structure_height_m,
            "water_structure_water_recess_m": relief.water_structure_recess_mm * to_m,
            "assembly_mode": gaps.assembly_mode,
            "assembly_horizontal_gap_mm": (
                gaps.assembly_horizontal_gap_mm if gaps.assembly_gap_enabled else 0.0),
            "assembly_vertical_gap_mm": (
                gaps.assembly_vertical_gap_mm if gaps.assembly_gap_enabled else 0.0),
            "minimum_wall_mm": self.printer.effective_minimum_wall_mm(),
            "base_thickness_m": self.base.thickness_mm * to_m,
            "minimum_subsurface_m": self.printer.effective_minimum_wall_mm() * to_m,
            "minimum_wall_m": self.printer.effective_minimum_wall_mm() * to_m,
        })

    def insert_depth_m(self, mm_per_m: float) -> float:
        return self.base.insert_depth_mm / float(mm_per_m)


def profile_schema() -> dict[str, Any]:
    """JSON Schema of the profile, with section groups for the dialog."""
    return RenderProfile.model_json_schema()


_LAYER_NAMES = tuple(LayerProfile.model_fields)
_ALL_LAYERS = set(_LAYER_NAMES)
_WATER_LAYERS = {"water", "sea", "rivers", "lakes"}


def _profile_with_layers(enabled: set[str], **sections: Any) -> RenderProfile:
    """Build a profile whose only enabled layers are ``enabled``.

    Road and aeroway categories follow the roads layer so the profile means the
    same thing to the mesher and to the settings dialog.
    """
    unknown = enabled - _ALL_LAYERS
    if unknown:
        raise ValueError(f"unknown layers: {sorted(unknown)}")
    roads = "roads" in enabled
    transport = sections.pop("transport", {})
    transport.setdefault("road_categories", {name: roads for name in DEFAULT_ROAD_CATEGORIES})
    transport.setdefault("aeroway_categories", {name: roads for name in DEFAULT_AEROWAY_CATEGORIES})
    return RenderProfile(
        layers={name: name in enabled for name in _LAYER_NAMES},
        transport=transport,
        **sections,
    )


def _builtin_definitions() -> dict[str, RenderProfile]:
    return {
        "default": RenderProfile(
            name="Default",
            description=(
                "Balanced map: terrain with buildings, roads, railways, water, "
                "walls and water-side structures."
            ),
        ),
        "terrain_only": _profile_with_layers(
            {"terrain"},
            name="Terrain Only",
            description=(
                "Bare ground surface with no mapped features, on a finer "
                "terrain grid for large areas such as mountain ranges."
            ),
            terrain={"grid_points": 100_000},
        ),
        "topographic_relief": _profile_with_layers(
            {"terrain"} | {"water", "sea", "lakes"},
            name="Topographic Relief",
            description=(
                "Landforms with the sea and lakes, heights doubled, on a "
                "flat-bottomed base. Rivers, buildings and transport are left out."
            ),
            terrain={"grid_points": 100_000},
            relief={"vertical_exaggeration": 2.0},
            base={"insert_depth_mode": "flat_fixed", "insert_depth_mm": 1.5},
        ),
        "hydrology_and_coast": _profile_with_layers(
            {"terrain", "structures"} | _WATER_LAYERS,
            name="Hydrology and Coast",
            description=(
                "Terrain with the sea, rivers, lakes and water-side "
                "structures such as piers and breakwaters."
            ),
        ),
        "racetrack": _profile_with_layers(
            {"terrain", "landcover", "buildings", "roads", "walls"} | _WATER_LAYERS,
            name="Racetrack",
            description=(
                "Terrain with its land cover and water, circuit surfaces, the "
                "buildings around them and mapped walls and fences, in a frame "
                "with the title, coordinates, scale and north arrow."
            ),
            transport={
                "road_categories": {
                    "major": False, "local": False, "access": False,
                    "active": False, "raceway": True,
                },
                "aeroway_categories": {name: False for name in DEFAULT_AEROWAY_CATEGORIES},
                "sidewalks": "off",
            },
            barriers={"fences": "symbolic"},
            labels={"frame_width_mm": 8.0, "title": True, "coordinates": True,
                    "scale_bar": True, "scale_ratio": True, "north_arrow": True},
        ),
        "map": _profile_with_layers(
            _ALL_LAYERS,
            name="Map",
            description=(
                "Flat map: every mapped feature on level ground, without "
                "elevation data."
            ),
            terrain={"elevation_mode": "flat"},
            base={"insert_depth_mode": "fixed", "insert_depth_mm": 0.6},
        ),
        "resin": RenderProfile(
            name="Resin",
            description=(
                "The default map for a resin (MSLA) printer: finer layers and "
                "minimums, one merged solid, a hollow base with vent channels "
                "and a bottom chamfer against the burn-in layers."
            ),
            printer=RESIN_PRINTER,
            base={"edge": "bottom_chamfer", "chamfer_mm": 0.4, "hollow": True,
                  "hollow_wall_mm": 1.5, "vents": True},
            relief={"rail_indication_width_mm": 0.2, "rail_indication_relief_mm": 0.1,
                    "sidewalk_curb_reveal_mm": 0.1},
            tiling={"pin_clearance_mm": 0.1, "dovetail_clearance_mm": 0.08},
            output={"assembly_mode": "single_watertight_solid"},
        ),
    }


def list_builtin_profiles() -> list[dict[str, Any]]:
    """Return the read-only profile catalogue, safe for callers to mutate."""
    return [
        {
            "id": profile_id,
            "name": profile.name,
            "description": profile.description,
            "profile": profile.model_dump(mode="json"),
        }
        for profile_id, profile in _builtin_definitions().items()
    ]


def builtin_profile_names() -> set[str]:
    return {profile.name.casefold() for profile in _builtin_definitions().values()}


def resolve_profile(profile: RenderProfile | None) -> RenderProfile:
    """Return a private copy of ``profile``, or the default profile."""
    return (profile or RenderProfile()).model_copy(deep=True)
