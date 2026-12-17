// The model-settings dialog, generated from GET /profiles/schema and the
// LAYOUT in settings-layout.js.

import { $, el, formatNumber } from "./ui.js";
import { getPath, setPath } from "./profiles.js";
import { convertsAtScale, fieldSchema, humanize, optionLabel, resolvedLayout } from "./settings-layout.js";

const RESERVED_MATERIAL_NAMES = ["off", "auto", "plain"];
const MAX_MATERIALS = 16;

/** The land-cover section with ``fn`` applied to a copy of it. */
function editLandcover(store, fn) {
  const next = JSON.parse(JSON.stringify(store.working.landcover));
  fn(next);
  store.set("landcover", next);
}

/** Options for a select, rebuilt only when the list changes. */
function setOptions(select, options) {
  const key = JSON.stringify(options);
  if (select.dataset.options === key) return;
  select.dataset.options = key;
  select.replaceChildren(...options.map(([value, text]) => el("option", { value, text })));
}

/** Filament-slot options: Default (0, the slicer chooses) and 1 to ``count``. */
const slotOptions = (count) => [["0", "Default"], ...Array.from({ length: count }, (_, i) => [String(i + 1), String(i + 1)])];

/** Move parts and materials on slots past ``count`` back to the default. */
function dropSlotsPast(profile, count) {
  const parts = profile.output.part_extruders;
  for (const key of Object.keys(parts)) if (parts[key] > count) parts[key] = 0;
  for (const material of Object.values(profile.landcover.materials)) if (material.extruder > count) material.extruder = 0;
}

const SECTION_OF_PROFILE = { layers: null };

// Same rules as PrinterProfile in render_profiles.py.
const RESIN_MINIMUM_WALL_MM = 0.4, RESIN_LINE_PIXELS = 4;
const autoMinimumWall = (p) => (p.technology === "resin" ? RESIN_MINIMUM_WALL_MM : 2 * p.nozzle_mm);
const minimumLine = (p) => (p.technology === "resin" ? RESIN_LINE_PIXELS * p.pixel_size_mm : p.nozzle_mm);

export class SettingsDialog {
  constructor(store, { getScale }) {
    this.store = store;
    this.getScale = getScale;  // () => mm per metre
    this.dialog = $("settings-dialog");
    this.current = "terrain";
    this.rows = [];
    this.query = "";
    $("settings-close").addEventListener("click", () => this.dialog.close());
    $("settings-done").addEventListener("click", () => this.dialog.close());
    $("settings-revert").addEventListener("click", () => store.revert());
    $("settings-search").addEventListener("input", (e) => { this.query = e.target.value.trim().toLowerCase(); this.renderContent(); });
    store.on((event) => {
      if (!this.dialog.open) return;
      if (event === "select") this.render(); else this.refresh();
    });
  }

  open(sectionId) {
    this.layout = resolvedLayout(this.store.schema);
    if (sectionId) this.current = sectionId;
    $("settings-search").value = this.query = "";
    this.render();
    this.dialog.showModal();
  }

  get minWall() {
    return this.store.working.printer.minimum_wall_mm || autoMinimumWall(this.store.working.printer);
  }

  get minLine() {
    return minimumLine(this.store.working.printer);
  }

  get minRelief() {
    const p = this.store.working.printer;
    return p.minimum_relief_mm || p.layer_height_mm;
  }

  render() {
    this.renderNav();
    this.renderContent();
    this.refresh();
  }

  renderNav() {
    const nav = $("settings-nav");
    nav.replaceChildren(
      el("div", { class: "nav-group" }, "The place ", el("span", { class: "unit" }, "· m")),
      ...this.layout.filter((s) => s.group === "place").map((s) => this.navItem(s)),
      el("div", { class: "nav-group" }, "The print ", el("span", { class: "unit mm" }, "· mm")),
      ...this.layout.filter((s) => s.group === "print").map((s) => this.navItem(s)),
    );
  }

  navItem(section) {
    const button = el("button", { type: "button", class: "nav-item", "data-section": section.id,
      "aria-current": String(section.id === this.current && !this.query),
      onclick: () => {
        this.current = section.id;
        $("settings-search").value = this.query = "";
        this.renderNav(); this.renderContent(); this.refresh();
      } }, section.title, el("span", { class: "count" }));
    return button;
  }

  renderContent() {
    const content = $("settings-content");
    this.rows = [];
    if (this.query) {
      const blocks = [];
      for (const section of this.layout) {
        const groups = section.groups.map((group) => ({ ...group, items: group.items.filter((item) => this.matches(item)) }))
          .filter((group) => group.items.length);
        if (groups.length) blocks.push(el("h3", { text: section.title }), ...groups.map((g) => this.renderGroup(section, g)));
      }
      content.replaceChildren(...(blocks.length ? blocks : [el("p", { class: "no-results", text: `No setting matches “${this.query}”.` })]));
    } else {
      const section = this.layout.find((s) => s.id === this.current);
      const head = el("div", { class: "section-head" },
        el("div", {}, el("h3", { text: section.title }),
          el("p", { class: "small muted", text: section.intro || (section.group === "place"
            ? "Real-world sizes in metres, used where the map data has none."
            : "Sizes on the printed model, in millimetres.") })),
        el("span", { class: "section-actions" },
          el("a", { class: "link-btn", href: `/manual/settings.html#${section.id}`,
            title: `What the ${section.title} settings do` }, "Help"),
          el("button", { type: "button", class: "link-btn", onclick: () => this.store.reset(this.sectionPaths(section)) }, "Reset section")));
      content.replaceChildren(head, ...section.groups.map((group) => this.renderGroup(section, group)));
    }
    this.refresh();
  }

  matches(item) {
    const meta = fieldSchema(this.store.schema, item.path);
    const text = `${item.title || (meta && meta.title)} ${meta && meta.help} ${item.path}`.toLowerCase();
    return text.includes(this.query);
  }

  sectionPaths(section) { return section.groups.flatMap((g) => g.items.map((i) => i.path)); }

  renderGroup(section, group) {
    // The third column only heads groups with a value it can convert.
    const converts = group.items.some((item) => convertsAtScale(fieldSchema(this.store.schema, item.path)));
    const printed = !converts ? "" : section.group === "place" ? "Printed" : "Real world";
    const scaleNote = () => `1:${formatNumber(1000 / this.getScale(), 0)}`;
    const head = el("div", { class: "grp-head" }, el("span", { text: group.title }), el("span", { text: "Value" }),
      el("span", { class: "printed-head", text: printed }));
    if (converts) this.rows.push({ update: () => {
      head.lastChild.title = `At the current scale, ${scaleNote()}`;
    } });
    const box = el("div", { class: "grp" }, head);
    for (const item of group.items) {
      const node = this.renderItem(section, group, item);
      if (node) box.append(node);
    }
    return box;
  }

  /** The land-cover material list: name, colour, filament slot, add and remove. */
  renderMaterials(item, title, name, modDot) {
    const store = this.store;
    const list = el("div", { class: "material-list" });
    const add = el("button", { type: "button", class: "link-btn", text: "Add material", onclick: () => {
      editLandcover(store, (lc) => {
        let n = Object.keys(lc.materials).length + 1;
        while (lc.materials[`material ${n}`]) n += 1;
        lc.materials[`material ${n}`] = { color: "#709a56", extruder: 0 };
      });
    } });
    const row = el("div", { class: "srow" }, name, el("span", { class: "ctl" }, add), el("span"));
    let renderedKeys = null;
    const build = (p) => {
      const materials = p.landcover.materials;
      const fdm = p.printer.technology === "fdm";
      list.replaceChildren(...Object.entries(materials).map(([key, material]) => {
        const nameInput = el("input", { class: "input", type: "text", value: key, maxlength: 32,
          "aria-label": `Material name: ${key}`,
          onchange: (e) => {
            const next = e.target.value.trim();
            const taken = next !== key && Object.keys(store.working.landcover.materials).includes(next);
            if (!next || taken || RESERVED_MATERIAL_NAMES.includes(next.toLowerCase())) {
              e.target.setAttribute("aria-invalid", "true");
              e.target.title = !next ? "A material needs a name." : taken ? "That name is taken." : `"${next}" is reserved.`;
              return;
            }
            e.target.removeAttribute("aria-invalid");
            if (next === key) return;
            editLandcover(store, (lc) => {
              lc.materials = Object.fromEntries(Object.entries(lc.materials).map(([k, v]) => [k === key ? next : k, v]));
              for (const c of Object.keys(lc.classes)) if (lc.classes[c] === key) lc.classes[c] = next;
              if (lc.terrain_material === key) lc.terrain_material = next;
            });
          } });
        const colour = el("input", { type: "color", value: material.color, "aria-label": `${key} colour`,
          oninput: (e) => editLandcover(store, (lc) => { lc.materials[key].color = e.target.value; }) });
        const slot = el("select", { class: "input", "aria-label": `${key} filament slot`,
          title: "Filament slot; Default leaves it to the slicer",
          onchange: (e) => editLandcover(store, (lc) => { lc.materials[key].extruder = Number(e.target.value); }) });
        setOptions(slot, slotOptions(p.printer.filament_slots));
        slot.value = String(material.extruder);
        const remove = el("button", { type: "button", class: "icon-btn", "aria-label": `Remove ${key}`, title: "Remove; its classes become off",
          text: "×", onclick: () => editLandcover(store, (lc) => {
            delete lc.materials[key];
            for (const c of Object.keys(lc.classes)) if (lc.classes[c] === key) lc.classes[c] = "off";
            if (lc.terrain_material === key) lc.terrain_material = "auto";
          }) });
        const users = Object.entries(p.landcover.classes).filter(([, m]) => m === key).length;
        return el("div", { class: "material-row" }, colour, nameInput,
          fdm ? el("label", { class: "small muted" }, "Filament ", slot) : el("span"),
          el("span", { class: "small muted", text: users ? `${users} class${users === 1 ? "" : "es"}` : "unused" }), remove);
      }));
    };
    this.rows.push({ update: (p) => {
      const keys = JSON.stringify([Object.keys(p.landcover.materials), p.printer.technology,
        p.printer.filament_slots, Object.values(p.landcover.materials).map((m) => m.extruder),
        Object.values(p.landcover.classes)]);
      if (keys !== renderedKeys) { build(p); renderedKeys = keys; }
      add.disabled = Object.keys(p.landcover.materials).length >= MAX_MATERIALS;
      modDot.hidden = JSON.stringify(p.landcover.materials) === JSON.stringify(getPath(store.base, item.path));
    }, path: item.path });
    return el("div", {}, row, list);
  }

  renderItem(section, group, item) {
    const meta = fieldSchema(this.store.schema, item.path);
    if (!meta) return null;
    const title = item.title || meta.title;
    const when = (p) => (!group.when || group.when(p)) && (!item.when || item.when(p));
    const store = this.store;
    const modDot = el("span", { class: "mod", hidden: true, "aria-label": "changed from profile" });
    const name = el("span", { class: "name" }, el("span", {}, title, meta.help ? el("span", { class: "help", text: meta.help }) : null), modDot);
    const printedCell = el("span", { class: "printed" });

    if (meta.kind === "checks") {
      const labels = meta.keys || {};
      const boxes = Object.keys(getPath(store.working, item.path) || labels).map((key) => {
        const input = el("input", { type: "checkbox", onchange: (e) => {
          store.set(item.path, { ...getPath(store.working, item.path), [key]: e.target.checked });
        } });
        return { key, input, label: el("label", {}, input, labels[key] || humanize(key)) };
      });
      const wrap = el("div", { class: "checks" }, ...boxes.map((b) => b.label));
      const headRow = el("div", { class: "srow sub" }, name, el("span", { class: "ctl" }), el("span"));
      const container = el("div", {}, headRow, wrap);
      this.rows.push({ update: (p) => {
        const value = getPath(p, item.path) || {};
        const enabled = when(p);
        boxes.forEach((b) => { b.input.checked = Boolean(value[b.key]); b.input.disabled = !enabled; });
        wrap.classList.toggle("off", !enabled); headRow.classList.toggle("off", !enabled);
        modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
      }, path: item.path });
      return container;
    }

    if (meta.kind === "materials") return this.renderMaterials(item, title, name, modDot);

    if (meta.kind === "material_choices" || meta.kind === "terrain_material") {
      // Selects whose options are the profile's land-cover materials.
      const fixed = meta.kind === "terrain_material"
        ? [["auto", "Auto: largest coverage"], ["plain", "Plain terrain"]] : [["off", "Off (plain terrain)"]];
      const optionsOf = (p) => [...fixed, ...Object.keys(p.landcover.materials).map((m) => [m, m])];
      const labels = meta.keys || {};
      const single = meta.kind === "terrain_material";
      // Keys under their group headings when the schema groups them.
      const groups = single ? [[null, [null]]]
        : meta.groups ? meta.groups
          : [[null, Object.keys(getPath(store.working, item.path) || labels)]];
      const grid = el("div", { class: "table-grid choice-grid" });
      const selects = groups.flatMap(([heading, keys]) => {
        if (heading) grid.append(el("h4", { class: "choice-heading", text: heading }));
        return keys.map((key) => {
          const select = el("select", { class: "input", "aria-label": key ? `${title}: ${labels[key] || humanize(key)}` : title,
            onchange: (e) => store.set(item.path, single ? e.target.value
              : { ...getPath(store.working, item.path), [key]: e.target.value }) });
          if (!single) grid.append(el("label", {}, labels[key] || humanize(key), select));
          return { key, select };
        });
      });
      const row = el("div", { class: `srow ${item.sub ? "sub" : ""}` }, name,
        el("span", { class: "ctl" }, single ? selects[0].select : null), el("span"));
      this.rows.push({ update: (p) => {
        const value = getPath(p, item.path);
        const enabled = when(p);
        selects.forEach((s) => {
          setOptions(s.select, optionsOf(p));
          s.select.value = single ? value : value[s.key];
          s.select.disabled = !enabled;
        });
        row.classList.toggle("off", !enabled); grid.classList.toggle("off", !enabled);
        modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
      }, path: item.path });
      return single ? row : el("div", {}, row, grid);
    }

    if (meta.kind === "filament_slots") {
      // A filament per part, chosen among the printer's slots.
      const grid = el("div", { class: "table-grid" });
      const selects = Object.keys(getPath(store.working, item.path) || {}).map((key) => {
        const select = el("select", { class: "input", "aria-label": `${title}: ${humanize(key)}`,
          onchange: (e) => store.set(item.path, { ...getPath(store.working, item.path), [key]: Number(e.target.value) }) });
        grid.append(el("label", {}, humanize(key), select));
        return { key, select };
      });
      const row = el("div", { class: "srow" }, name, el("span", { class: "ctl" }), el("span"));
      this.rows.push({ update: (p) => {
        const value = getPath(p, item.path) || {};
        const enabled = when(p);
        selects.forEach((s) => {
          setOptions(s.select, slotOptions(p.printer.filament_slots));
          s.select.value = String(value[s.key] || 0);
          s.select.disabled = !enabled;
        });
        row.classList.toggle("off", !enabled); grid.classList.toggle("off", !enabled);
        modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
      }, path: item.path });
      return el("div", {}, row, grid);
    }

    if (meta.kind === "colors") {
      const grid = el("div", { class: "color-grid" });
      const inputs = Object.keys(getPath(store.working, item.path) || {}).map((key) => {
        const input = el("input", { type: "color", "aria-label": `${title}: ${humanize(key)}`,
          oninput: (e) => store.set(item.path, { ...getPath(store.working, item.path), [key]: e.target.value }) });
        grid.append(el("label", {}, input, humanize(key)));
        return { key, input };
      });
      const row = el("div", { class: "srow" }, name, el("span", { class: "ctl" }), printedCell);
      this.rows.push({ update: (p) => {
        const value = getPath(p, item.path) || {};
        inputs.forEach((i) => { i.input.value = value[i.key]; });
        modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
      }, path: item.path });
      return el("div", {}, row, grid);
    }

    if (meta.kind === "table") {
      const grid = el("div", { class: "table-grid" });
      const inputs = Object.keys(getPath(store.working, item.path) || {}).map((key) => {
        const input = el("input", { class: "input num", type: "number", step: "any", min: 0,
          "aria-label": `${title}: ${humanize(key)}`,
          oninput: (e) => {
            const v = Number(e.target.value);
            if (e.target.value === "" || !(v > 0)) { e.target.setAttribute("aria-invalid", "true"); return; }
            e.target.removeAttribute("aria-invalid");
            store.set(item.path, { ...getPath(store.working, item.path), [key]: v });
          } });
        grid.append(el("label", {}, humanize(key), el("span", { class: `unit-input ${meta.unit === "mm" ? "mm" : ""}` }, input, el("span", { text: meta.unit }))));
        return { key, input };
      });
      const row = el("div", { class: `srow ${item.sub ? "sub" : ""}` }, name, el("span", { class: "ctl" }), printedCell);
      this.rows.push({ update: (p) => {
        const value = getPath(p, item.path) || {};
        const enabled = when(p);
        inputs.forEach((i) => { if (document.activeElement !== i.input) i.input.value = value[i.key]; i.input.disabled = !enabled; });
        row.classList.toggle("off", !enabled); grid.classList.toggle("off", !enabled);
        modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
        const values = Object.values(value);
        if (meta.unit === "m" && values.length) {
          const s = this.getScale();
          printedCell.textContent = `${formatNumber(Math.min(...values) * s)}–${formatNumber(Math.max(...values) * s)} mm`;
        }
      }, path: item.path });
      return el("div", {}, row, grid);
    }

    let control;
    let read;
    if (meta.kind === "boolean") {
      control = el("button", { type: "button", class: "switch", role: "switch", "aria-label": title,
        onclick: () => store.set(item.path, !getPath(store.working, item.path)) });
      read = (v) => control.setAttribute("aria-checked", String(Boolean(v)));
    } else if (meta.kind === "slot_count") {
      // Fewer slots move the parts on the slots removed back to the default.
      control = el("select", { class: "input", "aria-label": title, onchange: (e) => {
        const count = Number(e.target.value);
        dropSlotsPast(store.working, count);
        store.set(item.path, count);
      } }, ...Array.from({ length: meta.max - meta.min + 1 }, (_, i) => {
        const n = String(meta.min + i);
        return el("option", { value: n, text: n });
      }));
      read = (v) => { control.value = String(v); };
    } else if (meta.kind === "enum") {
      control = el("select", { class: "input", "aria-label": title, onchange: (e) => {
        // An option with presets (printer technology) also loads its typical
        // values into the same section, e.g. resin layer height and bed.
        const preset = meta.presets && meta.presets[e.target.value];
        if (preset) {
          const section = item.path.slice(0, item.path.lastIndexOf("."));
          for (const [key, value] of Object.entries(preset)) setPath(store.working, `${section}.${key}`, value);
        }
        store.set(item.path, e.target.value);
      } },
        ...meta.options.map((o) => el("option", { value: o, text: optionLabel(item.path, o) })));
      read = (v) => { control.value = v; };
    } else {
      const input = el("input", { class: "input num", type: "number", step: "any", "aria-label": title,
        min: meta.min, max: meta.max,
        oninput: (e) => {
          const raw = e.target.value;
          if (raw === "" && meta.nullable) { e.target.removeAttribute("aria-invalid"); return store.set(item.path, null); }
          const v = Number(raw);
          const ok = raw !== "" && Number.isFinite(v)
            && (meta.min === undefined || (meta.exclusiveMin ? v > meta.min : v >= meta.min))
            && (meta.max === undefined || v <= meta.max);
          if (!ok) { e.target.setAttribute("aria-invalid", "true"); return; }
          e.target.removeAttribute("aria-invalid");
          store.set(item.path, v);
        } });
      control = el("span", { class: `unit-input ${meta.unit === "mm" ? "mm" : ""}` }, input, el("span", { text: meta.unit }));
      read = (v) => {
        if (document.activeElement === input) return;
        input.value = v === null || v === undefined ? "" : v;
        if (meta.nullable) {
          input.placeholder = item.path.endsWith("minimum_wall_mm") ? `${formatNumber(autoMinimumWall(store.working.printer))} auto`
            : `${formatNumber(store.working.printer.layer_height_mm)} auto`;
        }
      };
      control.input = input;
    }
    const row = el("div", { class: `srow ${item.sub ? "sub" : ""}` }, name, el("span", { class: "ctl" }, control), printedCell);
    this.rows.push({ update: (p) => {
      const value = getPath(p, item.path);
      read(value);
      const enabled = when(p);
      (control.input || control).disabled = !enabled;
      row.classList.toggle("off", !enabled);
      modDot.hidden = JSON.stringify(value) === JSON.stringify(getPath(store.base, item.path));
      this.printed(meta, value, printedCell);
    }, path: item.path });
    return row;
  }

  printed(meta, value, cell) {
    cell.textContent = "";
    cell.classList.remove("warn");
    if (!Number.isFinite(value)) return;
    const scale = this.getScale();
    const thin = /width|diameter|thickness|frame/.test(meta.field) && !/lane/.test(meta.field);
    if (meta.unit === "m") {
      const mm = value * scale;
      cell.textContent = `${formatNumber(mm, mm < 1 ? 3 : 2)} mm`;
      if (thin && mm < this.minWall && mm > 0) { cell.textContent += ` · below ${formatNumber(this.minWall)} mm wall`; cell.classList.add("warn"); }
    } else if (convertsAtScale(meta)) {
      cell.textContent = `${formatNumber(value / scale, 2)} m`;
      const relief = /recess|reveal|relief/.test(meta.field);
      if (relief && value !== 0 && Math.abs(value) < this.minRelief) {
        cell.textContent += ` · below ${formatNumber(this.minRelief)} mm`; cell.classList.add("warn");
      } else if (/width/.test(meta.field) && value < this.minLine) {
        // A raised line needs one extrusion width (or a few resin pixels), not a full wall.
        const resin = this.store.working.printer.technology === "resin";
        cell.textContent += ` · below the ${formatNumber(this.minLine)} mm ${resin ? "minimum line" : "nozzle"}`;
        cell.classList.add("warn");
      }
    }
  }

  refresh() {
    const p = this.store.working;
    this.rows.forEach((row) => row.update(p));
    const changes = this.store.changes;
    const entry = this.store.selected;
    $("settings-subtitle").textContent = `Profile ${entry ? entry.name : ""}`
      + (changes.length ? ` · ${changes.length} change${changes.length === 1 ? "" : "s"}` : " · unchanged")
      + ` · printed sizes at 1:${formatNumber(1000 / this.getScale(), 0)}`;
    document.querySelectorAll("#settings-nav .nav-item").forEach((button) => {
      const section = this.layout.find((s) => s.id === button.dataset.section);
      const paths = this.sectionPaths(section);
      const count = changes.filter((c) => paths.some((path) => c === path || c.startsWith(`${path}.`))).length;
      button.querySelector(".count").textContent = count ? String(count) : "";
    });
    $("settings-revert").disabled = !changes.length;
  }
}

export { SECTION_OF_PROFILE };
