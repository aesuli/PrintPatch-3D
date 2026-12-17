// The settings reference, built from what the settings dialog itself uses:
// the profile schema (titles, help, bounds), the built-in Default profile
// (default values) and LAYOUT (sections, groups, order, dependencies). Only
// the notes per section are written by hand, in settings.html.

import { fieldSchema, humanize, optionLabel, resolvedLayout } from "/js/settings-layout.js";
import { getPath } from "/js/profiles.js";

const root = document.getElementById("settings-reference");
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([key, value]) => {
    if (key === "text") node.textContent = value; else node.setAttribute(key, value);
  });
  children.flat().forEach((child) => child !== null && child !== undefined && node.append(child));
  return node;
};
const number = (v) => (Number.isInteger(v) ? v.toLocaleString("en-GB") : String(v));
const withUnit = (v, unit) => `${number(v)}${unit ? ` ${unit}` : ""}`;
const anchorId = (path) => `set-${path.replace(/\./g, "-")}`;

async function load() {
  const [schema, catalogue] = await Promise.all([
    fetch("/profiles/schema").then((r) => r.json()),
    fetch("/profiles").then((r) => r.json()),
  ]);
  const defaults = (catalogue.profiles.find((p) => p.id === "default") || catalogue.profiles[0]).profile;
  return { schema, defaults, layout: resolvedLayout(schema) };
}

function render({ schema, defaults, layout }) {
  const titleOf = (path) => (fieldSchema(schema, path) || {}).title || humanize(path.split(".").pop());
  const name = (path, value) => (value === undefined ? `“${titleOf(path)}”` : optionLabel(path, value));
  const notes = document.getElementById("section-notes");

  const sections = layout.map((section) => {
    const place = section.group === "place";
    const block = el("section", { class: "ref-section" },
      el("h2", { id: section.id, "data-toc": section.title }, section.title,
        el("span", { class: `ref-tag ${place ? "unit-m" : "unit-mm"}`, text: place ? "The place · m" : "The print · mm" })));
    const own = notes && notes.querySelector(`[data-notes="${section.id}"]`);
    block.append(own || el("div", { class: "section-notes" }));
    if (own) own.classList.add("section-notes");
    section.groups.forEach((group) => {
      block.append(el("h3", { class: "ref-group", text: group.title }));
      group.items.forEach((item) => {
        const node = renderSetting(schema, defaults, item, group, name);
        if (node) block.append(node);
      });
    });
    return block;
  });
  root.replaceChildren(...sections);
  document.dispatchEvent(new Event("manual:contents"));
  // The anchors exist only now: go to the one the address names.
  if (location.hash) {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) target.scrollIntoView();
  }
}

function renderSetting(schema, defaults, item, group, name) {
  const meta = fieldSchema(schema, item.path);
  if (!meta) return null;
  const id = anchorId(item.path);
  const rows = [];
  const kind = describeKind(meta, item.path);
  if (kind) rows.push(["Value", kind]);
  rows.push(["Default", describeValue(meta, getPath(defaults, item.path), item.path)]);
  const conditions = [group.when, item.when].filter(Boolean).map((test) => test.text(name));
  if (conditions.length) rows.push(["Applies when", conditions.join(" and ")]);
  return el("article", { class: `setting${item.sub ? " sub" : ""}`, id },
    el("div", { class: "setting-head" },
      el("h4", { text: item.title || meta.title }),
      el("a", { class: "anchor", href: `#${id}`, title: "Link to this setting", text: "#" }),
      el("code", { text: item.path })),
    meta.help ? el("p", { text: `${meta.help}.`.replace(/\.\.$/, ".") }) : null,
    el("dl", {}, rows.flatMap(([dt, dd]) => [el("dt", { text: dt }), el("dd", {}, dd)])));
}

function range(meta) {
  const low = meta.min === undefined ? null : `${meta.exclusiveMin ? "more than" : "from"} ${number(meta.min)}`;
  const high = meta.max === undefined ? null : `up to ${number(meta.max)}`;
  return [low, high].filter(Boolean).join(", ");
}

function describeKind(meta, path) {
  const unit = meta.unit;
  switch (meta.kind) {
    case "boolean": return "On or off";
    case "enum": return el("span", { class: "values" }, meta.options.map((o) => el("span", { text: optionLabel(path, o) })));
    case "number": {
      const bounds = range(meta);
      const what = unit === "m" ? "Metres in the real world" : unit === "mm" ? "Millimetres on the print" : "A number";
      return `${what}${bounds ? `, ${bounds}` : ""}${meta.nullable ? "; empty for automatic" : ""}`;
    }
    case "table": return `A value per type, in ${unit === "m" ? "metres" : unit === "mm" ? "millimetres" : "units"}`;
    case "slot_count": return `A number, ${range(meta)}`;
    case "filament_slots": return "A filament slot per part, up to the number of filament slots, or Default (the slicer chooses)";
    case "checks": return "A switch per type";
    case "colors": return "A colour per part";
    case "materials": return "A list of named materials, each with a colour and a filament slot";
    case "material_choices": return "A material per kind of area, or off";
    case "terrain_material": return "Auto, plain terrain, or one of the materials";
    default: return null;
  }
}

function chips(entries) {
  return el("span", { class: "values" }, entries.map(([label, value, colour]) => el("span", {},
    colour ? el("i", { class: "swatch", style: `background:${colour}` }) : null,
    value === undefined ? label : `${label} ${value}`)));
}

function describeValue(meta, value, path) {
  const labels = meta.keys || {};
  switch (meta.kind) {
    case "boolean": return value ? "On" : "Off";
    case "enum": return optionLabel(path, value);
    case "number": return value === null || value === undefined ? "Automatic" : withUnit(value, meta.unit);
    case "checks": {
      const keys = Object.keys(value || {});
      return keys.every((k) => value[k]) ? "All on"
        : chips(keys.map((k) => [`${labels[k] || humanize(k)}: ${value[k] ? "on" : "off"}`]));
    }
    case "table": return chips(Object.entries(value || {}).map(([k, v]) => [humanize(k), withUnit(v, meta.unit)]));
    case "colors": return chips(Object.entries(value || {}).map(([k, v]) => [humanize(k), undefined, v]));
    case "slot_count": return String(value);
    case "filament_slots": return Object.values(value || {}).every((v) => !v) ? "All default"
      : chips(Object.entries(value || {}).map(([k, v]) => [humanize(k), v || "default"]));
    case "materials": return chips(Object.entries(value || {}).map(([k, v]) => [k, undefined, v.color]));
    case "material_choices": {
      const order = meta.groups ? meta.groups.flatMap(([, keys]) => keys) : Object.keys(value || {});
      return chips(order.map((k) => [`${labels[k] || humanize(k)} →`, value[k]]));
    }
    case "terrain_material": return value === "auto" ? "Auto: largest coverage" : value === "plain" ? "Plain terrain" : value;
    default: return JSON.stringify(value);
  }
}

load().then(render).catch((error) => {
  root.replaceChildren(el("p", { class: "ref-status",
    text: `The settings reference is read from the running PrintPatch server and could not be loaded (${error.message}).` }));
});
