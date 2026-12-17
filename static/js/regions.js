// Regions page: the OSM extracts and DEM tiles on this computer, their
// download and processing jobs, the disk, and the catalogue to add more.

import { $, el, ask, toast, onThemeChange } from "./ui.js";
import { baseStyle, applyTheme, boundsOf, zoomForBBox } from "./map.js";

// ── Formatting ───────────────────────────────────────────────────────
export function bytes(value) {
  if (!Number.isFinite(value)) return "—";
  if (value >= 1e9) return `${(value / 1e9).toFixed(value >= 100e9 ? 0 : 1)} GB`;
  if (value >= 1e6) return `${Math.round(value / 1e6)} MB`;
  return `${Math.max(1, Math.round(value / 1e3))} kB`;
}

export function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 60) return "< 1 min";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `~${minutes} min`;
  const h = Math.floor(minutes / 60), m = minutes % 60;
  return m ? `~${h} h ${m} min` : `~${h} h`;
}

function day(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

function speed(bps) { return Number.isFinite(bps) && bps > 0 ? `${(bps / 1e6).toFixed(1)} MB/s` : "—"; }

function pct(done, total) { return total ? Math.min(100, Math.round(100 * done / total)) : 0; }

const STATE_LABEL = {
  ready: "Ready", queued: "Queued", downloading: "Downloading", waiting: "Waiting to process",
  processing: "Processing", paused: "Paused", failed: "Failed", rebuild: "Needs rebuilding",
};
const STATE_CLASS = {
  ready: "ok", queued: "neutral", downloading: "warn", waiting: "neutral", processing: "info",
  paused: "neutral", failed: "err", rebuild: "info",
};
const STATE_COLOR = {
  ready: "#1d7f4b", queued: "#8a94a6", waiting: "#8a94a6", paused: "#8a94a6",
  downloading: "#f08c00", processing: "#1f5fbf", failed: "#c0322f", rebuild: "#1f5fbf",
};
const STEPS = [["filter", "Filter tags"], ["import", "Import"], ["index", "Spatial index"]];
const ACTIVE = new Set(["queued", "downloading", "waiting", "processing"]);

async function call(path, options = {}) {
  const response = await fetch(path, options.body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.body),
  } : {});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
  return data;
}

// ── Controller ───────────────────────────────────────────────────────
export function createRegions({ onChange, onShowMap }) {
  const state = {
    view: null,            // GET /regions
    catalogue: null,       // GET /regions/catalogue
    info: new Map(),       // id -> /regions/catalogue/info
    selected: null,
    expanded: new Set(),
    query: "",
    visible: false,
    timer: null,
    map: null,
  };

  // ── Polling ──
  async function poll() {
    clearTimeout(state.timer);
    try {
      state.view = await call("/regions");
      render();
      onChange(state.view);
    } catch (error) {
      $("jobs-pill").hidden = false;
      $("jobs-text").textContent = "Server unreachable";
      $("jobs-dot").className = "status-dot error";
    }
    const active = state.view && state.view.regions.some((r) => ACTIVE.has(r.state));
    state.timer = setTimeout(poll, active ? 1500 : 20000);
  }

  async function act(action, body, done) {
    try {
      const view = await call(`/regions/${action}`, { body });
      state.view = view;
      if (done) done(view);
      render();
      onChange(view);
      refreshCoverageMap();
      poll();
    } catch (error) {
      toast(error.message, 7000);
    }
  }

  // ── Header indicator ──
  function renderPill() {
    const regions = state.view ? state.view.regions : [];
    const running = regions.filter((r) => ACTIVE.has(r.state));
    const failed = regions.filter((r) => r.state === "failed");
    const lead = running.find((r) => r.state === "downloading" || r.state === "processing") || running[0];
    $("jobs-pill").hidden = !lead;
    if (lead) {
      const job = lead.job || {};
      const verb = { downloading: "Downloading", processing: "Processing", queued: "Queued", waiting: "Waiting" }[lead.state];
      let amount = "";
      if (lead.state === "downloading") amount = ` · ${pct((job.osm || {}).done, (job.osm || {}).total)} %`;
      if (lead.state === "processing") amount = ` · ${stepPercent(job)} %`;
      $("jobs-text").textContent = `${verb} ${lead.name}${amount}`;
      $("jobs-more").textContent = running.length > 1 ? `· ${running.length - 1} more` : "";
      $("jobs-dot").className = "status-dot pending";
    }
    $("failed-pill").hidden = !failed.length;
    $("failed-text").textContent = failed.length === 1 ? "1 region failed" : `${failed.length} regions failed`;
  }

  function stepPercent(job) {
    const index = STEPS.findIndex(([key]) => key === job.step);
    if (index < 0) return 0;
    const within = job.step_estimate_s ? Math.min(0.95, (job.step_elapsed_s || 0) / job.step_estimate_s) : 0;
    const shares = [0.3, 0.6, 0.1];
    const before = shares.slice(0, index).reduce((a, b) => a + b, 0);
    return Math.round(100 * (before + shares[index] * within));
  }

  // ── Page ──
  function render() {
    renderPill();
    if (!state.view) return;
    const first = state.view.first_run;
    document.body.classList.toggle("first-run", first);
    $("regions-title").textContent = first ? "Choose a first region" : "Regions";
    $("regions-lead").textContent = first
      ? "PrintPatch needs map data (OpenStreetMap) and terrain (DEM) on this computer before it can build patches. Pick the smallest region that covers what you want to print — you can add or remove regions any time from Regions."
      : "Patches can be built where a region is ready. OSM features come from Geofabrik extracts; terrain from 1° DEM tiles.";
    $("nav-map").disabled = first;
    $("nav-map").title = first ? "Add a region first" : "";
    renderDisk();
    renderRegions();
    if (!state.catalogue) loadCatalogue();
    else renderSelection();
  }

  function renderDisk() {
    const d = state.view.disk;
    const panel = $("disk-panel");
    if (state.view.first_run) {
      panel.replaceChildren(el("div", { class: "rg-facts" },
        fact("Free", `${bytes(d.free)} of ${bytes(d.total)}`),
        fact("Download speed", state.view.download_bps ? `~${speed(state.view.download_bps)}` : "not measured yet"),
        fact("Safety margin", bytes(d.margin))));
      return;
    }
    const room = d.used + d.free;
    const parts = [
      ["osm", "OSM", d.osm, "seg-osm"], ["dem", "DEM", d.dem, "seg-dem"],
      ["cache", "Cache", d.cache || 0, "seg-cache"], ["exports", "Exports", d.exports || 0, "seg-exports"],
      ["temporary", "Temporary", d.temporary, "seg-temp"], ["reserved", "Reserved for jobs", d.reserved, "seg-reserved"],
    ];
    const legend = parts.filter(([, , value]) => value > 0).map(([key, label, value, cls]) => el("span", { class: "rg-legend" },
      el("i", { class: cls }), `${label} ${bytes(value)}`,
      key === "dem" && d.dem_unused_tiles ? el("button", { type: "button", class: "link-btn", onclick: deleteUnused },
        ` · ${d.dem_unused_tiles} unused (${bytes(d.dem_unused)}): delete`) : null,
      key === "cache" ? el("button", { type: "button", class: "link-btn", onclick: clearCache }, " · clear") : null,
      key === "exports" ? el("button", { type: "button", class: "link-btn", onclick: deleteExports }, " · delete") : null));
    const margin = el("input", { class: "input num rg-margin", type: "number", min: "0", step: "1",
      value: String(Math.round(d.margin / 1e9)), "aria-label": "Safety margin in GB" });
    margin.addEventListener("change", () => {
      const value = Number(margin.value);
      if (Number.isFinite(value) && value >= 0) act("margin", { margin_bytes: Math.round(value * 1e9) });
    });
    const notice = d.low
      ? el("div", { class: "rg-notice err" }, icon("alert"), el("span", {},
        `Only ${bytes(d.free_after_jobs)} will be free after the running jobs, below the safety margin. Remove a region or free space on the disk.`))
      : el("div", { class: "rg-notice warn" }, icon("alert"), el("span", {},
        `After the running and queued jobs ${bytes(d.free_after_jobs)} will be free. New regions are refused if they would leave less than `,
        margin, " GB."));
    panel.replaceChildren(
      el("div", { class: "rg-disk-head" },
        el("h2", {}, "Disk"),
        el("span", {}, el("b", {}, bytes(d.used)), " used by PrintPatch"),
        el("span", { class: "muted" }, el("b", {}, bytes(d.free)), ` free of ${bytes(d.total)}`),
        d.reserved ? el("span", { class: "muted" }, el("b", {}, bytes(d.reserved)), " more needed by running and queued jobs (peak)") : null),
      el("div", { class: "rg-track big", role: "img", "aria-label": legend.map((n) => n.textContent).join(", ") },
        ...parts.map(([, , value, cls]) => el("span", { class: cls, style: `width:${(100 * value / room).toFixed(2)}%` }))),
      el("div", { class: "rg-legends" }, ...legend, el("span", { class: "muted" }, "The bar is PrintPatch's data plus the free space")),
      notice,
    );
  }

  function fact(label, value) {
    return el("span", {}, el("span", { class: "muted" }, `${label} `), el("b", {}, value));
  }

  async function deleteUnused() {
    const d = state.view.disk;
    if (await ask({ title: "Delete unused DEM tiles?", text: `${d.dem_unused_tiles} tiles (${bytes(d.dem_unused)}) are not part of any region.`, ok: "Delete", danger: true }) === null) return;
    act("delete-unused-tiles", {}, (view) => toast(`Freed ${bytes(view.result.freed_bytes)}.`));
  }

  async function clearCache() {
    if (await ask({ title: "Clear the cache?", text: "Previews and models are computed again the next time.", ok: "Clear" }) === null) return;
    act("clear-cache", {});
  }

  async function deleteExports() {
    if (await ask({ title: "Delete the exported files?", text: "Files you already downloaded are not affected. Exports older than a week are deleted anyway.", ok: "Delete", danger: true }) === null) return;
    act("delete-exports", {}, (view) => toast(`Freed ${bytes(view.result.freed_bytes)}.`));
  }

  function renderRegions() {
    const list = $("my-regions");
    const regions = state.view.regions;
    list.hidden = !regions.length;
    if (!regions.length) return;
    const running = regions.filter((r) => ACTIVE.has(r.state)).length;
    list.replaceChildren(
      el("div", { class: "rg-section-head" }, el("h2", {}, "Your regions"),
        el("span", { class: "muted small" }, `${regions.length}${running ? " · downloads run in parallel, processing one at a time" : ""}`)),
      ...regions.map(regionCard));
  }

  function pill(stateName, extra) {
    return el("span", { class: `rg-pill ${STATE_CLASS[stateName]}` }, extra || STATE_LABEL[stateName]);
  }

  function regionCard(r) {
    const job = r.job;
    const head = el("div", { class: "rg-card-head" },
      el("h3", {}, r.name), el("span", { class: "muted small" }, r.path.join(" › ")));
    const actions = el("div", { class: "rg-actions" });
    const body = [];
    const id = r.id;
    const button = (label, action, cls = "btn") => el("button", { type: "button", class: cls, onclick: action }, label);

    if (job && job.kind === "update") {
      head.append(pill("ready"), pill(r.state, `Updating · ${STATE_LABEL[r.state].toLowerCase()}`));
      body.push(el("p", { class: "small muted" }, "The current data stays in use until the update is ready."));
    } else if (!job) {
      head.append(pill(r.state));
      if (r.update_available) head.append(el("span", { class: "rg-pill info" }, "Update available"));
    } else {
      const extra = r.state === "queued" && r.queue_position ? `Queued · ${ordinal(r.queue_position)}`
        : r.state === "failed" ? `Failed · ${job.error && job.error.in === "processing" ? "processing" : "download"}` : null;
      head.append(pill(r.state, extra));
    }
    head.append(el("span", { class: "grow" }), actions);

    if (!job) {
      const shared = Object.entries(r.tiles_shared_with);
      body.push(el("dl", { class: "rg-facts-grid" },
        factBlock("OSM data", `${day(r.installed && r.installed.osm_date)} · ${bytes(r.osm_bytes)}`),
        factBlock("Newest on Geofabrik", day(r.latest_date)),
        factBlock("DEM", `${r.tiles_on_disk} / ${r.tiles} tiles · ${bytes(r.dem_bytes)}`),
        factBlock("Removing frees", bytes(r.frees_bytes) + (r.tiles_kept_on_remove
          ? ` (${r.tiles_kept_on_remove} tiles shared with ${shared.map(([name]) => name).join(", ")} kept)` : ""))));
      if (r.state === "rebuild") body.push(el("p", { class: "small muted" }, "This version of PrintPatch stores map data differently: download the region again to use it."));
      if (r.update_available || r.state === "rebuild") {
        actions.append(button(`Update${r.update_bytes ? ` · ${bytes(r.update_bytes)}` : ""}`, () => act("update", { id }), "btn primary"));
      }
      actions.append(button("Remove…", async () => {
        const kept = r.tiles_kept_on_remove ? ` ${r.tiles_kept_on_remove} DEM tiles stay for other regions.` : "";
        if (await ask({ title: `Remove ${r.name}?`, text: `Frees ${bytes(r.frees_bytes)}.${kept} Patches there will have no data until you add it again.`, ok: "Remove", danger: true }) === null) return;
        act("remove", { id }, (view) => { toast(`${r.name} removed · ${bytes(view.result.freed_bytes)} freed.`); state.info.clear(); loadCatalogue(); });
      }, "btn danger"));
    } else {
      if (r.state === "downloading" || r.state === "paused" || (r.state === "failed" && job.error && job.error.in !== "processing")) {
        body.push(el("div", { class: "rg-progress-grid" }, osmProgress(job), demProgress(r, job)));
      }
      if (r.state === "queued" || r.state === "waiting") {
        body.push(el("p", { class: "small" }, r.state === "waiting"
          ? `Downloaded. Processing (${duration(job.process_s)}) starts when the region ahead of it finishes.`
          : `${bytes((job.osm || {}).total)} + ${Math.max(0, r.tiles - r.tiles_on_disk)} new DEM tiles · processing ${duration(job.process_s)} after the download`));
      }
      if (r.state === "processing") body.push(processSteps(job));
      if (r.state === "downloading") {
        body.push(el("p", { class: "small muted" },
          `Next: processing (${duration(job.process_s)}, needs up to ${bytes(job.temp_bytes)} temporary space).`));
      }
      if ((r.state === "processing" || r.state === "waiting") && r.tiles_on_disk === r.tiles) {
        body.push(el("p", { class: "small muted" }, `DEM ${r.tiles_on_disk} / ${r.tiles} tiles ready — terrain-only patches already work here.`));
      }
      if (r.state === "failed" && job.error) {
        const when = job.error.at ? new Date(job.error.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
        body.push(el("p", { class: "small" }, `${job.error.message}${when ? ` · ${when}` : ""}.`,
          job.error.in !== "processing" && (job.osm || {}).done ? " The partial download is kept, so Retry resumes." : ""));
      }
      if (r.state === "downloading") actions.append(button("Pause", () => act("pause", { id })));
      if (r.state === "paused") actions.append(button("Resume", () => act("resume", { id }), "btn primary"));
      if (r.state === "failed") {
        const done = (job.osm || {}).done;
        actions.append(button(done && job.error.in !== "processing" ? `Retry from ${bytes(done)}` : "Retry", () => act("retry", { id }), "btn primary"));
      }
      const cancelLabel = r.state === "failed" ? "Discard" : r.state === "queued" ? "Remove from queue" : "Cancel";
      actions.append(button(cancelLabel, async () => {
        const what = job.kind === "update" ? "The update stops; the current data stays." : "Its downloaded files are deleted.";
        if (await ask({ title: `${cancelLabel} ${r.name}?`, text: what, ok: cancelLabel, danger: true }) === null) return;
        act("cancel", { id });
      }, "btn danger"));
    }
    return el("article", { class: `rg-card${r.state === "failed" ? " failed" : ""}` }, head, ...body);
  }

  function factBlock(label, value) {
    return el("div", {}, el("dt", { class: "muted small" }, label), el("dd", {}, value));
  }

  function progressBlock(label, right, fillParts, note) {
    return el("div", { class: "rg-progress" },
      el("div", { class: "rg-progress-head" }, el("span", {}, label), el("span", { class: "tabular" }, right)),
      el("div", { class: "rg-track" }, ...fillParts.map(([width, cls]) => el("span", { class: cls, style: `width:${width}%` }))),
      el("div", { class: "small muted tabular" }, note));
  }

  function osmProgress(job) {
    const osm = job.osm || {};
    const p = pct(osm.done, osm.total);
    const complete = osm.total && osm.done >= osm.total;
    return progressBlock("OSM extract", `${bytes(osm.done)} / ${bytes(osm.total)} · ${p} %`, [[p, complete ? "seg-ok" : "seg-active"]],
      complete ? "Downloaded"
        : job.phase === "downloading" ? (osm.bps ? `${speed(osm.bps)} · about ${duration(job.osm_left_s)} left` : "Starting…")
          : job.phase === "paused" ? "Paused" : "Stopped");
  }

  function demProgress(r, job) {
    const dem = job.dem || {};
    const total = dem.total || r.tiles;
    const existing = pct(dem.existing || 0, total);
    const done = pct(dem.done || 0, total);
    return progressBlock("DEM tiles", `${dem.done || 0} / ${total} · ${done} %`,
      [[existing, "seg-dem"], [Math.max(0, done - existing), "seg-active"]],
      dem.existing ? `${dem.existing} already on disk${job.dem_left_s ? ` · about ${duration(job.dem_left_s)} left` : ""}`
        : job.dem_left_s ? `about ${duration(job.dem_left_s)} left` : "");
  }

  function processSteps(job) {
    const index = STEPS.findIndex(([key]) => key === job.step);
    return el("ol", { class: "rg-steps" }, ...STEPS.map(([key, label], i) => {
      const done = i < index, current = i === index;
      const within = current && job.step_estimate_s ? Math.min(95, Math.round(100 * (job.step_elapsed_s || 0) / job.step_estimate_s)) : 0;
      const text = done ? `${i + 1} · ${label} · done`
        : current ? `${i + 1} · ${label} · ${within} % · ${clock(job.step_elapsed_s)}` : `${i + 1} · ${label}`;
      return el("li", { class: done ? "done" : current ? "current" : "muted" }, el("span", {}, text),
        el("div", { class: "rg-track" }, el("span", { class: done ? "seg-ok" : "seg-info", style: `width:${done ? 100 : within}%` })));
    }));
  }

  // ── Catalogue ──
  async function loadCatalogue(refresh = false) {
    try {
      state.catalogue = await call(`/regions/catalogue${refresh ? "?refresh=1" : ""}`);
      renderCatalogue();
    } catch (error) {
      $("catalogue-list").replaceChildren(el("li", { class: "rg-row muted" }, `Cannot load the Geofabrik catalogue: ${error.message}`));
      state.catalogue = null;
    }
  }

  function children(parent) {
    return state.catalogue.regions.filter((r) => (r.parent || null) === parent);
  }

  function renderCatalogue() {
    if (!state.catalogue) return;
    const list = $("catalogue-list");
    const q = state.query.trim().toLowerCase();
    const rows = [];
    if (q) {
      const byId = new Map(state.catalogue.regions.map((r) => [r.id, r]));
      state.catalogue.regions.filter((r) => r.name.toLowerCase().includes(q)).slice(0, 60).forEach((r) => {
        const path = [];
        for (let p = r.parent; p && byId.has(p); p = byId.get(p).parent) path.unshift(byId.get(p).name);
        rows.push(row(r, 0, path.join(" › ")));
      });
      if (!rows.length) rows.push(el("li", { class: "rg-row muted" }, "No region matches."));
    } else {
      const walk = (parent, depth) => children(parent).forEach((r) => {
        rows.push(row(r, depth));
        if (state.expanded.has(r.id)) walk(r.id, depth + 1);
      });
      walk(null, 0);
    }
    list.replaceChildren(...rows);
    rows.forEach((node) => node.dataset && node.dataset.id && ensureInfo(node.dataset.id, false));
  }

  function row(r, depth, path = "") {
    const kids = state.query ? [] : children(r.id);
    const info = state.info.get(r.id);
    const toggle = kids.length ? el("button", { type: "button", class: "rg-toggle", "aria-expanded": String(state.expanded.has(r.id)),
      "aria-label": `${state.expanded.has(r.id) ? "Collapse" : "Expand"} ${r.name}`,
      onclick: (ev) => { ev.stopPropagation(); state.expanded.has(r.id) ? state.expanded.delete(r.id) : state.expanded.add(r.id); renderCatalogue(); } },
    state.expanded.has(r.id) ? "▾" : "▸") : el("span", { class: "rg-toggle-space" });
    let meta = "";
    let metaClass = "muted";
    if (r.mine) meta = "yours";
    else if (info) {
      if (info.conflict) meta = info.conflict;
      else if (!info.fits && info.osm_bytes) { meta = `Needs ~${bytes(info.done_bytes + info.temp_bytes)} · too large`; metaClass = "err"; }
      else meta = `${bytes(info.done_bytes)} · ${duration((info.download_s || 0) + (info.process_s || 0))}`;
    } else if (r.bytes) meta = bytes(r.bytes);
    const button = el("button", { type: "button", class: "rg-row-main", "aria-pressed": String(state.selected === r.id),
      onclick: () => select(r.id) },
    el("span", { class: "grow" }, r.name, path ? el("span", { class: "muted small" }, ` · ${path}`) : null),
    el("span", { class: `small ${metaClass}` }, meta));
    const li = el("li", { class: `rg-row${state.selected === r.id ? " selected" : ""}`, style: `padding-left:${8 + depth * 16}px` }, toggle, button);
    li.dataset.id = r.id;
    return li;
  }

  // Sizes of the rows on screen, three at a time; the selected one at once.
  const infoQueue = [];
  const infoPending = new Set();
  let infoRunning = 0;
  function ensureInfo(id, urgent) {
    if (state.info.has(id) || infoPending.has(id)) return;
    if (urgent) { fetchInfo(id, false); return; }
    if (!infoQueue.includes(id) && infoQueue.length < 40) infoQueue.push(id);
    pump();
  }
  function fetchInfo(id, queued) {
    infoPending.add(id);
    if (queued) infoRunning++;
    call(`/regions/catalogue/info?id=${encodeURIComponent(id)}`).then((info) => {
      state.info.set(id, info);
    }).catch(() => {}).finally(() => {
      infoPending.delete(id);
      if (queued) infoRunning--;
      renderCatalogue();
      if (state.selected === id) renderSelection();
      pump();
    });
  }
  function pump() {
    while (infoRunning < 3 && infoQueue.length) {
      const id = infoQueue.shift();
      if (!state.info.has(id) && !infoPending.has(id)) fetchInfo(id, true);
    }
  }

  async function select(id) {
    state.selected = id;
    state.info.delete(id);  // the disk may have changed: estimate again
    ensureInfo(id, true);
    renderCatalogue();
    renderSelection();
  }

  function renderSelection() {
    const box = $("catalogue-detail");
    const info = state.selected && state.info.get(state.selected);
    const entry = state.selected && state.catalogue && state.catalogue.regions.find((r) => r.id === state.selected);
    box.hidden = !state.selected;
    if (!state.selected) return;
    if (!info) {
      box.replaceChildren(el("p", { class: "muted small" }, `Asking Geofabrik about ${entry ? entry.name : state.selected}…`));
      return;
    }
    refreshCoverageMap();
    const fits = info.fits && !info.conflict;
    const total = (info.download_s || 0) + (info.process_s || 0);
    box.replaceChildren(
      el("div", { class: "rg-detail-head" }, el("b", {}, info.name), el("span", { class: "muted small" }, info.path.concat(info.name).join(" › "))),
      el("dl", { class: "rg-dl" },
        el("dt", {}, "OSM extract"), el("dd", {}, `${bytes(info.osm_bytes)} · data from ${day(info.osm_date)}`),
        el("dt", {}, "DEM tiles"), el("dd", {}, `${info.tiles}${info.tiles_shared ? ` (${info.tiles_shared} already on disk)` : ""} · ${bytes(info.dem_bytes)}`),
        el("dt", {}, "Disk when done"), el("dd", {}, `+${bytes(info.done_bytes)}`),
        el("dt", {}, "Peak while processing"), el("dd", {}, `+${bytes(info.temp_bytes)} more`),
        el("dt", {}, "Download"), el("dd", {}, info.download_s ? `${duration(info.download_s)} at ${speed(state.view && state.view.download_bps)} (measured)` : "speed not measured yet"),
        el("dt", {}, "Processing"), el("dd", {}, info.process_s ? duration(info.process_s) : "—")),
      el("div", { class: "rg-track", role: "img", "aria-label": `Disk after adding: ${bytes(info.free_after_bytes)} free` },
        el("span", { class: "seg-osm", style: `width:${barShare(info.done_bytes)}%` }),
        el("span", { class: "seg-reserved", style: `width:${barShare(info.temp_bytes)}%` })),
      info.conflict
        ? el("div", { class: "rg-notice warn small" }, icon("alert"), el("span", {}, info.conflict))
        : el("div", { class: `check-line ${fits ? "ok" : "err"}` }, icon(fits ? "check" : "alert"),
          el("span", {}, fits ? `Fits: ${bytes(info.free_after_bytes)} free when done (margin ${bytes(state.view.disk.margin)})` : info.fit_message)),
      el("button", { type: "button", class: "btn primary big", disabled: !fits,
        onclick: (ev) => { ev.currentTarget.disabled = true; act("add", { id: info.id }, () => { state.selected = null; state.info.clear(); renderCatalogue(); renderSelection(); }); } },
      `Download ${info.name}`),
      state.view.first_run ? el("p", { class: "small muted" },
        `Terrain-only patches work as soon as the DEM tiles are in. Roads, buildings and water follow when processing ends${total ? ` (${duration(total)} in all)` : ""}. You can leave this page; progress shows in the header.`) : "",
    );
  }

  function barShare(value) {
    const d = state.view.disk;
    return Math.min(100, (100 * value / Math.max(1, d.free_after_jobs))).toFixed(2);
  }

  // ── Map of the regions ──
  function initMap() {
    if (state.map || !window.maplibregl) return;
    try {
      state.map = new window.maplibregl.Map({ container: "regions-map", style: baseStyle(), center: [10, 45], zoom: 3, attributionControl: false });
    } catch (error) {  // no WebGL: the page works without its map
      $("regions-map").replaceChildren(el("p", { class: "muted small rg-map-note" }, `The map cannot be shown: ${error.message}`));
      state.map = false;
      return;
    }
    state.map.addControl(new window.maplibregl.NavigationControl({ showCompass: false }), "top-right");
    onThemeChange((theme) => applyTheme(state.map, theme));
    state.map.on("load", () => {
      state.map.addSource("regions", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      state.map.addLayer({ id: "regions-fill", type: "fill", source: "regions", paint: { "fill-color": ["get", "color"], "fill-opacity": 0.18 } });
      state.map.addLayer({ id: "regions-line", type: "line", source: "regions", paint: { "line-color": ["get", "color"], "line-width": 1.5 } });
      state.map.addSource("candidate", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      state.map.addLayer({ id: "candidate-line", type: "line", source: "candidate", paint: { "line-color": "#f08c00", "line-width": 2, "line-dasharray": [3, 2] } });
      state.map.on("click", "regions-fill", (ev) => {
        const id = ev.features[0] && ev.features[0].properties.id;
        const card = id && [...document.querySelectorAll("#my-regions article h3")].find((h) => h.textContent === ev.features[0].properties.name);
        if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
      });
      refreshCoverageMap(true);
    });
  }

  let fitted = false;
  async function refreshCoverageMap(fit = false) {
    if (!state.map || !state.map.getSource("regions")) return;
    let coverage;
    try { coverage = await call("/regions/coverage"); } catch (_) { return; }
    coverage.features.forEach((f) => { f.properties.color = STATE_COLOR[f.properties.state] || "#8a94a6"; });
    state.map.getSource("regions").setData(coverage);
    const info = state.selected && state.info.get(state.selected);
    const candidate = info && info.geometry ? { type: "Feature", geometry: info.geometry, properties: {} } : null;
    state.map.getSource("candidate").setData({ type: "FeatureCollection", features: candidate ? [candidate] : [] });
    const target = candidate ? { type: "FeatureCollection", features: [candidate] } : coverage.features.length ? coverage : null;
    if (target && (candidate || fit || !fitted)) {
      fitted = true;
      const b = boundsOf(target);
      state.map.fitBounds([[b.west, b.south], [b.east, b.north]], { padding: 30, duration: candidate ? 400 : 0, maxZoom: 9 });
    }
  }

  // ── Wiring ──
  $("catalogue-search").addEventListener("input", (ev) => { state.query = ev.target.value; renderCatalogue(); });
  $("catalogue-refresh").addEventListener("click", () => { state.info.clear(); loadCatalogue(true); });
  $("failed-pill").addEventListener("click", () => show());
  $("jobs-pill").addEventListener("click", () => show());

  function show() {
    state.visible = true;
    $("regions-page").hidden = false;
    $("app-layout").hidden = true;
    $("nav-regions").setAttribute("aria-checked", "true");
    $("nav-map").setAttribute("aria-checked", "false");
    initMap();
    if (state.map) { state.map.resize(); refreshCoverageMap(); }
    poll();
  }

  function hide() {
    state.visible = false;
    $("regions-page").hidden = true;
    $("app-layout").hidden = false;
    $("nav-regions").setAttribute("aria-checked", "false");
    $("nav-map").setAttribute("aria-checked", "true");
    onShowMap();
  }

  $("nav-regions").addEventListener("click", show);
  $("nav-map").addEventListener("click", () => { if (!$("nav-map").disabled) hide(); });

  return {
    state, show, hide, poll,
    get anyReady() {
      return Boolean(state.view && state.view.regions.some((r) => r.installed && r.state !== "rebuild"));
    },
  };
}

function ordinal(n) { return `${n}${n === 1 ? "st" : n === 2 ? "nd" : n === 3 ? "rd" : "th"}`; }

function clock(seconds) {
  if (!Number.isFinite(seconds)) return "";
  const s = Math.round(seconds);
  return s >= 60 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
}

const ICONS = {
  alert: "M12 3l10 18H2z M12 10v5 M12 18v.5",
  check: "M5 12l5 5 9-10",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "15"); svg.setAttribute("height", "15"); svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none"); svg.setAttribute("stroke", "currentColor"); svg.setAttribute("stroke-width", "2.2");
  svg.setAttribute("aria-hidden", "true"); svg.setAttribute("class", "rg-icon");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}
