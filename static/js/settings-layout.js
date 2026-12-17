// What the model-settings dialog shows, and in which order: shared by the
// dialog (settings.js) and the manual's settings reference
// (manual/settings-ref.js), so the manual follows every change here.
//
// LAYOUT decides grouping, order and dependencies; titles, help, bounds and
// defaults come from the schema (GET /profiles/schema). Any schema field
// LAYOUT does not mention is appended to its section under "More", so every
// setting is reachable. A new section id needs its notes in
// static/manual/settings.html (tests/test_manual.py checks).

import { getPath } from "./profiles.js";

export const ENUM_LABELS = {
  monotone: "Never flowing uphill", terrain: "Follow the terrain",
  dem: "Elevation data", flat: "Flat",
  osm_only: "Mapped only", infer_tagged: "Mapped + tagged", infer_all: "Every street", off: "None",
  flush: "Flush", curb: "Curb", raised: "Raised",
  terrain_following: "Follow terrain", omit: "Omit",
  literal: "As mapped", exaggerate: "Widen to minimum wall", trim: "Trim thin parts",
  symbolic: "Symbolic",
  bottom: "To model bottom", fixed: "Fixed, follows surface", flat_fixed: "Fixed, flat underside",
  separate_semantic_solids: "Separate parts", single_watertight_solid: "One merged solid",
  straight: "Straight", bottom_chamfer: "Bottom chamfer",
  none: "Don't split", butt: "Flat butt joints", pins: "Alignment pins", dovetails: "Dovetails",
  solid: "Solid to the ground", open: "Open, on supports", as_mapped: "As mapped (may float)",
  ground: "At ground level", solid_on_land: "Solid on land", solid_everywhere: "Solid everywhere",
  fdm: "Filament (FDM)", resin: "Resin (MSLA/DLP)",
};
export const FENCE_LABELS = { off: "Off", symbolic: "Symbolic" };

// Each test carries `text(name)`: the condition in words, for the manual.
// `name(path)` is a setting's title, `name(path, value)` an option's label.
const test = (fn, text) => Object.assign(fn, { text });
const on = (path) => test((p) => getPath(p, path) === true, (name) => `${name(path)} is on`);
const not = (path, value) => test((p) => getPath(p, path) !== value,
  (name) => `${name(path)} is not ${name(path, value)}`);
const is = (path, value) => test((p) => getPath(p, path) === value,
  (name) => `${name(path)} is ${name(path, value)}`);
const all = (...tests) => test((p) => tests.every((t) => t(p)),
  (name) => tests.map((t) => t.text(name)).join(" and "));
const anyLabel = test((p) => ["title", "coordinates", "scale_bar", "scale_ratio", "north_arrow"].some((k) => getPath(p, `labels.${k}`)),
  () => "any label is on");

// Settings with a value at the other scale: real-world metres show their
// printed size, relief millimetres their real-world size.
export const convertsAtScale = (meta) => Boolean(meta)
  && (meta.unit === "m" || (meta.unit === "mm" && meta.kind === "number" && meta.path.startsWith("relief.")));

// Item: "section.field" or {path, sub, when, title}. Group: {title, when, items}.
export const LAYOUT = [
  { group: "place", id: "terrain", title: "Terrain & coast", groups: [
    { title: "Include", items: ["layers.terrain"] },
    { title: "Elevation & coast", items: ["terrain.elevation_mode",
      { path: "terrain.grid_points", when: is("terrain.elevation_mode", "dem") }, "terrain.sea_level_offset_m",
      "terrain.coast_adjust_distance_m", "terrain.coast_bank_blend_distance_m"] },
    { title: "Breaklines", when: is("terrain.elevation_mode", "dem"), items: ["terrain.breakline_cliffs",
      "terrain.breakline_retaining_walls", "terrain.breakline_embankments", "terrain.breakline_earthworks",
      { path: "terrain.earthwork_slope_deg", sub: true, when: on("terrain.breakline_earthworks") },
      "terrain.breakline_reach_m"] },
  ] },
  { group: "place", id: "landcover", title: "Land cover", groups: [
    { title: "Include", items: [{ path: "layers.landcover", when: on("layers.terrain") }] },
    { title: "Materials", when: all(on("layers.terrain"), on("layers.landcover")), items: [
      "landcover.materials", "landcover.classes", "landcover.terrain_material"] },
  ] },
  { group: "place", id: "transport", title: "Roads & transport", groups: [
    { title: "Include", items: [
      "layers.roads",
      { path: "transport.road_categories", when: on("layers.roads") },
      { path: "transport.aeroway_categories", title: "Aeroways", when: on("layers.roads") },
      "layers.railways",
    ] },
    { title: "Road geometry", when: on("layers.roads"), items: ["transport.fallback_road_width_m",
      "transport.lane_width_m", "transport.minimum_lanes_width_m", "transport.road_widths_m", "transport.junction_corner_radius_m", "transport.width_taper_m_per_m"] },
    { title: "Sidewalks & steps", when: on("layers.roads"), items: [
      "transport.sidewalks",
      { path: "transport.sidewalk_style", sub: true, when: not("transport.sidewalks", "off") },
      { path: "transport.default_sidewalk_width_m", sub: true, when: not("transport.sidewalks", "off") },
      "transport.steps"] },
    { title: "Rail", when: on("layers.railways"), items: ["transport.railway_default_width_m",
      "transport.tram_default_width_m", "transport.railway_gauge_side_allowance_m",
      "transport.railway_minimum_gauge_width_m", "transport.rail_platform_default_width_m",
      "transport.rail_platform_height_m", "transport.railway_rail_indications"] },
  ] },
  { group: "place", id: "buildings", title: "Buildings", groups: [
    { title: "Include", items: ["layers.buildings"] },
    { title: "Heights", when: on("layers.buildings"), items: ["buildings.default_building_height_m",
      "buildings.house_floor_height_m", "buildings.default_floor_height_m", "buildings.typology_heights_m",
      "buildings.landmark_heights_m"] },
    { title: "Volumes", when: on("layers.buildings"), items: ["buildings.light_structures",
      { path: "buildings.post_spacing_m", sub: true, when: not("buildings.light_structures", "solid") },
      "buildings.thicken_thin_parts"] },
    { title: "Roofs", when: on("layers.buildings"), items: ["buildings.roofs",
      { path: "buildings.roof_resolution_mm", sub: true, when: on("buildings.roofs") }] },
    { title: "Ground", items: [
      "buildings.rebuild_ground",
      { path: "buildings.ground_margin_m", sub: true, when: on("buildings.rebuild_ground") },
      { path: "buildings.level_ground", when: on("layers.buildings") },
      { path: "buildings.pad_blend_m", sub: true, when: all(on("layers.buildings"), on("buildings.level_ground")) },
      { path: "buildings.pad_max_relief_m", when: on("layers.buildings") }] },
  ] },
  { group: "place", id: "water", title: "Water", groups: [
    { title: "Include", items: ["layers.water",
      { path: "layers.sea", sub: true, when: on("layers.water") },
      { path: "layers.rivers", sub: true, when: on("layers.water") },
      { path: "layers.lakes", sub: true, when: on("layers.water") }] },
    { title: "Widths", when: on("layers.water"), items: ["water.fallback_waterway_width_m", "water.waterway_widths_m"] },
    { title: "River levels", when: all(on("layers.water"), on("layers.rivers")), items: ["water.river_profile",
      { path: "water.river_bank_blend_m", sub: true, when: is("water.river_profile", "monotone") }] },
  ] },
  { group: "place", id: "bridges", title: "Bridges", groups: [
    { title: "Deck", items: ["bridges.deck_thickness_m", "bridges.clearance_m", "bridges.road_ramp_grade_pct", "bridges.railway_ramp_grade_pct"] },
    { title: "Supports", items: ["bridges.below",
      { path: "bridges.pier_spacing_m", sub: true, when: not("bridges.below", "solid_everywhere") },
      { path: "bridges.pier_thickness_m", sub: true, when: not("bridges.below", "solid_everywhere") },
      "bridges.abutments",
      { path: "bridges.abutment_depth_m", sub: true, when: on("bridges.abutments") },
      "bridges.mapped_supports",
      { path: "bridges.support_diameter_m", sub: true, when: on("bridges.mapped_supports") }] },
  ] },
  { group: "place", id: "tunnels", title: "Tunnels & culverts", groups: [
    { title: "Include", items: ["tunnels.road_portals", "tunnels.pedestrian_portals", "tunnels.railway_portals",
      "tunnels.culvert_portals"] },
    { title: "Openings", items: [
      { path: "tunnels.road_clear_height_m", when: on("tunnels.road_portals") },
      { path: "tunnels.pedestrian_clear_height_m", when: on("tunnels.pedestrian_portals") },
      { path: "tunnels.railway_clear_height_m", when: on("tunnels.railway_portals") },
      "tunnels.side_clearance_m"] },
    { title: "Headwalls", items: ["tunnels.side_frame_m", "tunnels.top_frame_m", "tunnels.headwall_thickness_m",
      "tunnels.foundation_embed_m"] },
    { title: "Hillside", items: ["tunnels.cover_search_m", "tunnels.backfill"] },
    { title: "Culverts", when: on("tunnels.culvert_portals"), items: ["tunnels.culvert_clear_height_m", "tunnels.culvert_frame_m"] },
  ] },
  { group: "place", id: "structures", title: "Water-side structures", groups: [
    { title: "Include", items: ["layers.structures"] },
    { title: "Dimensions", when: on("layers.structures"), items: ["structures.default_water_structure_height_m", "structures.water_structure_widths_m"] },
  ] },
  { group: "place", id: "barriers", title: "Walls & barriers", groups: [
    { title: "Include", items: ["layers.walls",
      { path: "barriers.walls", sub: true, when: on("layers.walls") },
      { path: "barriers.retaining_walls", sub: true, when: on("layers.walls") },
      { path: "barriers.fences", sub: true, when: on("layers.walls") },
      { path: "barriers.hedges", sub: true, when: on("layers.walls") }] },
    { title: "Walls", when: on("layers.walls"), items: ["barriers.wall_heights_m", "barriers.wall_widths_m"] },
    { title: "Fences & hedges", when: on("layers.walls"), items: [
      { path: "barriers.fence_height_m", when: not("barriers.fences", "off") },
      { path: "barriers.fence_width_m", when: not("barriers.fences", "off") },
      { path: "barriers.hedge_height_m", when: not("barriers.hedges", "off") },
      { path: "barriers.hedge_width_m", when: not("barriers.hedges", "off") }] },
  ] },
  { group: "print", id: "scale", title: "Scale", intro: "The scale new and switched patches start from; the Print size step sets each patch's own.", groups: [
    { title: "Scale", items: ["scale.default_denominator"] },
  ] },
  { group: "print", id: "printer", title: "Printer", groups: [
    { title: "Machine", items: ["printer.technology",
      { path: "printer.nozzle_mm", sub: true, when: is("printer.technology", "fdm") },
      { path: "printer.pixel_size_mm", sub: true, when: is("printer.technology", "resin") },
      "printer.layer_height_mm", "printer.bed_width_mm", "printer.bed_depth_mm", "printer.bed_height_mm"] },
    { title: "Printable minimums", items: ["printer.minimum_wall_mm", "printer.minimum_relief_mm"] },
  ] },
  { group: "print", id: "filaments", title: "Filaments",
    intro: "Multi-filament printing: how many filaments the printer holds, and which one each part takes. Land-cover materials take theirs in Land cover.",
    groups: [
      { title: "Printer", when: is("printer.technology", "fdm"), items: ["printer.filament_slots"] },
      { title: "Filament by part", when: is("printer.technology", "fdm"), items: ["output.part_extruders"] },
    ] },
  { group: "print", id: "base", title: "Base", groups: [
    { title: "Base", items: ["base.thickness_mm", "base.insert_depth_mode",
      { path: "base.insert_depth_mm", sub: true, when: not("base.insert_depth_mode", "bottom") },
      { path: "base.flat_segment_rise_mm", sub: true, when: is("base.insert_depth_mode", "flat_fixed") }] },
    { title: "Edge", items: ["base.edge",
      { path: "base.chamfer_mm", sub: true, when: is("base.edge", "bottom_chamfer") }] },
    { title: "Hollow", items: ["base.hollow",
      { path: "base.hollow_wall_mm", sub: true, when: on("base.hollow") },
      { path: "base.vents", sub: true, when: on("base.hollow") },
      { path: "base.vent_size_mm", sub: true, when: all(on("base.hollow"), on("base.vents")) }] },
  ] },
  { group: "print", id: "relief", title: "Relief & recesses", groups: [
    { title: "Terrain", items: ["relief.vertical_exaggeration"] },
    { title: "Recesses", items: [
      { path: "relief.road_recess_mm", when: on("layers.roads") },
      { path: "relief.sidewalk_curb_reveal_mm", when: all(on("layers.roads"), not("transport.sidewalks", "off")) },
      { path: "relief.railway_recess_mm", when: on("layers.railways") },
      { path: "relief.still_water_recess_mm", when: on("layers.water") },
      { path: "relief.flowing_water_recess_mm", when: on("layers.water") },
      { path: "relief.water_structure_recess_mm", when: on("layers.structures") },
      { path: "relief.landcover_thickness_mm", when: all(on("layers.terrain"), on("layers.landcover")) }] },
    { title: "Rail indications", when: all(on("layers.railways"), on("transport.railway_rail_indications")),
      items: ["relief.rail_indication_width_mm", "relief.rail_indication_relief_mm"] },
  ] },
  { group: "print", id: "generalisation", title: "Generalisation", groups: [
    { title: "Narrower than the minimum wall", items: [
      { path: "generalisation.roads", when: on("layers.roads") },
      { path: "generalisation.railways", when: on("layers.railways") },
      { path: "generalisation.waterways", when: on("layers.water") },
      { path: "generalisation.minor_waterways_up_to", when: on("layers.rivers") },
      { path: "generalisation.walls", when: on("layers.walls") },
      "generalisation.areas"] },
  ] },
  { group: "print", id: "labels", title: "Frame & labels", groups: [
    { title: "Frame", items: ["labels.frame_width_mm"] },
    { title: "Labels", items: ["labels.title", "labels.coordinates", "labels.scale_bar", "labels.scale_ratio", "labels.north_arrow",
      { path: "labels.text_height_mm", when: anyLabel },
      { path: "labels.emboss_mm", when: anyLabel }] },
  ] },
  { group: "print", id: "tiling", title: "Tiles", groups: [
    { title: "Splitting", items: ["tiling.join",
      { path: "tiling.margin_mm", sub: true, when: not("tiling.join", "none") },
      { path: "tiling.seam_margin_mm", sub: true, when: not("tiling.join", "none") },
      { path: "tiling.pin_diameter_mm", sub: true, when: is("tiling.join", "pins") },
      { path: "tiling.pin_length_mm", sub: true, when: is("tiling.join", "pins") },
      { path: "tiling.pin_clearance_mm", sub: true, when: is("tiling.join", "pins") },
      { path: "tiling.dovetail_mm", sub: true, when: is("tiling.join", "dovetails") },
      { path: "tiling.dovetail_clearance_mm", sub: true, when: is("tiling.join", "dovetails") }] },
  ] },
  { group: "print", id: "output", title: "Output & assembly", groups: [
    { title: "Parts", items: ["output.assembly_mode",
      { path: "output.assembly_gap_enabled", when: is("output.assembly_mode", "separate_semantic_solids") },
      { path: "output.assembly_horizontal_gap_mm", sub: true, when: all(is("output.assembly_mode", "separate_semantic_solids"), on("output.assembly_gap_enabled")) },
      { path: "output.assembly_vertical_gap_mm", sub: true, when: all(is("output.assembly_mode", "separate_semantic_solids"), on("output.assembly_gap_enabled")) }] },
    { title: "Colours", items: ["output.part_colors"] },
  ] },
];

/** The label an option of a select shows. */
export function optionLabel(path, value) {
  return (path.startsWith("barriers.") ? FENCE_LABELS[value] : null) || ENUM_LABELS[value] || humanize(String(value));
}

export function humanize(key) {
  const text = key.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function fieldSchema(schema, path) {
  const [section, field] = path.split(".");
  const ref = schema.properties[section] && schema.properties[section].$ref;
  const def = ref ? schema.$defs[ref.split("/").pop()] : null;
  const prop = def && def.properties[field];
  if (!prop) return null;
  const nullable = Array.isArray(prop.anyOf);
  const base = nullable ? prop.anyOf.find((t) => t.type !== "null") : prop;
  let kind = base.type;
  if (base.enum) kind = "enum";
  if (kind === "integer") kind = "number";
  if (kind === "object") {
    const valueType = base.additionalProperties && base.additionalProperties.type;
    kind = valueType === "boolean" ? "checks" : valueType === "string" ? "colors" : "table";
  }
  if (prop.widget) kind = prop.widget;
  return {
    path, field, kind, nullable,
    title: prop.title || humanize(field),
    help: prop.description || "",
    min: base.minimum ?? base.exclusiveMinimum, max: base.maximum ?? base.exclusiveMaximum,
    exclusiveMin: base.exclusiveMinimum !== undefined,
    options: base.enum, keys: prop.keys || null, groups: prop.groups || null, presets: prop.presets || null,
    unit: field.endsWith("_mm") ? "mm" : field.endsWith("_m") ? "m" : "",
  };
}

export function allSchemaPaths(schema) {
  const out = [];
  for (const [section, prop] of Object.entries(schema.properties)) {
    if (!prop.$ref) continue;
    const def = schema.$defs[prop.$ref.split("/").pop()];
    for (const field of Object.keys(def.properties)) out.push(`${section}.${field}`);
  }
  return out;
}

/** Build the layout with "More" groups for fields LAYOUT omits. */
export function resolvedLayout(schema) {
  const layout = JSON.parse(JSON.stringify(LAYOUT, (k, v) => (typeof v === "function" ? undefined : v)));
  // Restore predicate functions (lost by the JSON copy).
  layout.forEach((section, si) => section.groups.forEach((group, gi) => {
    group.when = LAYOUT[si].groups[gi].when;
    group.items = LAYOUT[si].groups[gi].items.map((item) => (typeof item === "string" ? { path: item } : item));
  }));
  const used = new Set(layout.flatMap((s) => s.groups.flatMap((g) => g.items.map((i) => i.path))));
  const sectionFor = (profileSection) => layout.find((s) => s.groups.some((g) => g.items.some((i) => i.path.startsWith(`${profileSection}.`))));
  for (const path of allSchemaPaths(schema)) {
    if (used.has(path)) continue;
    const target = sectionFor(path.split(".")[0]) || layout[0];
    let more = target.groups.find((g) => g.title === "More");
    if (!more) { more = { title: "More", items: [] }; target.groups.push(more); }
    more.items.push({ path });
  }
  return layout;
}
