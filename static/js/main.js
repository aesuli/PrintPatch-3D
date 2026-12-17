// PrintPatch 3D — app wiring: sidebar steps, jobs, menus, services.

import {
  $, el, ask, toast, segmented, initMenus, initTheme, downloadUrl, downloadJson,
  readJsonFile, slug, formatNumber, formatDuration, storageGet, storageSet,
} from "./ui.js";
import { createMap, metersSize, selectionToPatch, patchToSelection } from "./map.js";
import { ProfileStore, PatchStore, BUILTIN, clone, getSort, setSort, sortedIndices } from "./profiles.js";
import { SettingsDialog } from "./settings.js";
import { startJob, resumeJob, JobCancelledError } from "./jobs.js";
import { createRegions } from "./regions.js";
import { initPlaceSearch, parseLatLon, resultBounds } from "./search.js";
import { initHelp } from "./help.js";

const LOD_CAPTIONS = {
  high: "Finest terrain grid · least simplification",
  med: "Medium terrain grid · moderate simplification",
  low: "Coarse terrain grid · strong simplification",
};
// Detail follows the print scale: what still shows at about a millimetre
// (same rule as lod_for_scale in geo.py). Picking one by hand overrides it
// until a new area is drawn.
function lodForScale(denominator) {
  return denominator <= 10000 ? "high" : denominator <= 25000 ? "med" : "low";
}
const FORMAT_HINTS = {
  "3mf": "3MF keeps each layer as a separate coloured part",
  stl: "STL is a single uncoloured mesh",
  obj: "OBJ with one material per layer",
};
const SUMMARY_LABELS = {
  buildings: "buildings", roads: "roads & paths", railways: "railways",
  water: "water", walls: "walls", structures: "structures", landcover: "land-cover areas",
};

const app = {
  patchChoice: "current",     // "current" | "saved:<index>"
  title: "",                  // printed title; empty falls back to the patch name
  patchBase: null,            // patchState() of the saved patch as loaded or last saved
  lodManual: false,
  extract: null,              // last extract result
  previewStale: false,        // summary no longer matches the settings
  approxStale: false,         // approximate 3D model misses a non-live change
  busy: false,
  job: null,                  // running job handle
  previewJob: null,
  lastExport: null,           // {result, format, filename}
  view: "map",                // "map" | "3d"
  model: "approx",            // "approx" | "exact"
  exact: null,                // {key, triangles, stale} of the last generated model
};

// The time estimate of the current settings (see scheduleEstimate).
const estimate = { key: null, result: null, pending: null, timer: null, confirmed: null };

let regions = null;  // the Regions page (created below, once the map exists)
let mapReady;
const mapIsReady = new Promise((resolve) => { mapReady = resolve; });
const profiles = new ProfileStore();
const patches = new PatchStore();
initTheme();
initHelp();

const mapCtl = createMap({
  container: "map",
  onSelection: (selection, mode) => {
    if (mode === "draw") { app.patchChoice = "current"; setScale(profileScale()); }
    if (mode === "draw") app.lodManual = false;
    if (!app.lodManual) lod.value = autoLod();
    refreshPatchSelect();
    invalidate();
  },
  onToolChange: () => syncTools(),
  onReady: () => { restorePatch(); mapReady(); },
});

const lod = segmented($("detail-seg"), "lod", () => { app.lodManual = true; invalidate(); });
const format = segmented($("format-seg"), "format", () => { syncFooter(); });
lod.value = "high";
format.value = "3mf";

const settings = new SettingsDialog(profiles, { getScale: currentMmPerM });

// ── 3D view ──────────────────────────────────────────────────────────
const view = segmented($("view-seg"), "view", (v) => setView(v));
const modelSeg = segmented($("model-seg"), "model", (m) => { app.model = m; updateViewer(); });
view.value = "map";
modelSeg.value = "approx";
let viewerModule = null;
let viewer = null;
let exactShown = null;
let viewerTimer = null;

async function ensureViewer() {
  if (viewer) return viewer;
  viewerModule = await import("./viewer.js");
  viewer = viewerModule.createViewer($("viewer-canvas"));
  return viewer;
}

async function setView(v) {
  app.view = v;
  view.value = v;
  document.body.classList.toggle("view-3d", v === "3d");
  $("viewer").hidden = v !== "3d";
  if (v !== "3d") { if (viewer) viewer.setActive(false); return; }
  try {
    await ensureViewer();
    viewer.setActive(true);
    updateViewer(true);
  } catch (error) {
    showViewerMessage(`The 3D viewer could not load (${error.message}).`);
  }
}

function showViewerMessage(text) {
  $("viewer-empty").hidden = !text;
  $("viewer-empty").textContent = text || "";
}

function setNote(text, stale = false) {
  $("viewer-note").textContent = text;
  $("viewer-note").classList.toggle("stale", stale);
}

// Same area (centre, size and rotation; the shape is drawn live).
function samePatch(a, b) {
  if (!a || !b) return false;
  return Math.abs(a.center.lon - b.center.lon) < 1e-7 && Math.abs(a.center.lat - b.center.lat) < 1e-7
    && Math.abs(a.width_m - b.width_m) < 0.01 && Math.abs(a.height_m - b.height_m) < 0.01
    && Math.abs(((a.rotation_deg || 0) - (b.rotation_deg || 0) + 540) % 360 - 180) < 0.01;
}

// Models are only shown for the area they were built for.
function currentArea() { return mapCtl.selection ? selectionToPatch(mapCtl.selection) : null; }
const extractForArea = () => (app.extract && samePatch(app.extract.patch, currentArea()) ? app.extract : null);
const exactForArea = () => (app.exact && samePatch(app.exact.patch, currentArea()) ? app.exact : null);

function updateViewer(now = false) {
  clearTimeout(viewerTimer);
  if (app.view !== "3d" || !viewer) return;
  if (!now) { viewerTimer = setTimeout(() => updateViewer(true), 120); return; }
  const exact = exactForArea();
  $("model-seg").querySelector('[data-model="exact"]').disabled = !exact;
  if (app.model === "exact" && !exact) app.model = "approx";
  modelSeg.value = app.model;
  if (app.model === "exact") return showExact();
  exactShown = null;
  const extract = extractForArea();
  if (!extract) {
    viewer.clear();
    setNote("");
    return showViewerMessage(!mapCtl.selection ? "Select an area on the map to see it in 3D."
      : app.extract ? "The area changed — run Preview to see it in 3D."
        : "Run Preview to see an approximate 3D model.");
  }
  showViewerMessage("");
  try {
    viewer.show(viewerModule.buildApproximate(extract, profiles.working, currentMmPerM(), {
      shape: (mapCtl.selection && mapCtl.selection.shape) || "rectangle", title: currentTitle(),
    }));
  } catch (error) {
    console.error(error);
    return showViewerMessage(`Could not build the approximate model: ${error.message}`);
  }
  setNote(app.approxStale
    ? "Approximate · out of date for some changes — Update preview"
    : "Approximate · scale, base, exaggeration and layers update live", app.approxStale);
}

async function showExact() {
  const exact = app.exact;
  const note = () => setNote(`Exact · the generated model · ${formatNumber(exact.triangles / 1e6, 2)} M triangles`
    + (exact.stale ? " · settings changed since" : ""), exact.stale);
  if (exactShown === exact.key) return note();
  showViewerMessage("Loading the exact model…");
  try {
    const response = await fetch(`/models/${exact.key}/mesh.bin`);
    if (!response.ok) throw new Error(response.status === 404 ? "it is no longer cached — generate it again" : `HTTP ${response.status}`);
    const model = viewerModule.parseMeshBin(await response.arrayBuffer());
    if (app.model !== "exact") return;
    viewer.show(model);
    exactShown = exact.key;
    showViewerMessage("");
    note();
  } catch (error) {
    showViewerMessage(`Could not load the exact model: ${error.message}`);
  }
}

$("viewer-reset").addEventListener("click", () => viewer && viewer.resetView());

// ── Map tools ────────────────────────────────────────────────────────
document.querySelectorAll("[data-tool]").forEach((button) => {
  button.addEventListener("click", () => mapCtl.setTool(button.dataset.tool));
});

function syncTools() {
  document.querySelectorAll("[data-tool]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.tool === mapCtl.tool));
    button.disabled = app.busy && button.dataset.tool === "draw";
  });
  const hint = $("map-hint");
  if (app.busy) hint.textContent = "Generating the model — the patch is locked";
  else if (mapCtl.tool === "draw") hint.textContent = "Drag to draw a patch · Esc to cancel";
  else if (!mapCtl.selection) hint.textContent = "Choose Draw patch (R) or hold Shift and drag to select an area";
  else hint.textContent = "Drag corners to resize · drag the round handle to rotate";
}

// ── Area ─────────────────────────────────────────────────────────────
function refreshPatchSelect() {
  const select = $("patch-select");
  const saved = patches.list;
  select.replaceChildren(
    el("option", { value: "current", text: mapCtl.selection ? "Unsaved selection" : "No selection" }),
    ...(saved.length ? [el("optgroup", { label: "Saved patches" },
      ...sortedIndices(saved, getSort("patches")).map((i) => el("option", { value: `saved:${i}`, text: saved[i].name })))] : []),
  );
  select.value = app.patchChoice;
  if (select.value !== app.patchChoice) select.value = app.patchChoice = "current";
  markEdited(select, patchDirty());
}

// Marks the chosen option of a list as edited (its saved values differ).
function markEdited(select, dirty) {
  select.querySelectorAll("option").forEach((option) => {
    if (!option.dataset.name) option.dataset.name = option.textContent;
    option.textContent = option.dataset.name + (dirty && option.value === select.value ? " (edited)" : "");
  });
}

// ── Patch edit state ─────────────────────────────────────────────────
// A saved patch keeps its area, shape, rotation, printed title, scale and detail.
function savedIndex() {
  return app.patchChoice.startsWith("saved:") ? Number(app.patchChoice.slice(6)) : -1;
}
function patchValues() {
  return { title: app.title, scale_denominator: positive("scale-denominator") || 5000, lod: lod.value,
    patch: selectionToPatch(mapCtl.selection) };
}
// Rounded so map round trips do not count as edits.
function patchState() {
  if (!mapCtl.selection) return null;
  return JSON.stringify(patchValues(), (_, v) => (typeof v === "number" ? Number(v.toPrecision(9)) : v));
}
function patchDirty() { return savedIndex() >= 0 && patchState() !== app.patchBase; }

async function confirmDiscard(kind, name) {
  return ask({ title: "Discard changes?", text: `Unsaved changes to the ${kind} “${name}” will be lost.`, ok: "Discard", danger: true });
}

function loadPatch(index) {
  const item = patches.list[index];
  if (!item) return;
  app.patchChoice = `saved:${index}`;
  app.title = item.title || "";
  $("scale-denominator").value = item.scale_denominator > 0 ? item.scale_denominator : profileScale();
  mapCtl.setSelection(patchToSelection(item.patch), { fit: true });
  // A saved detail that differs from the scale's default counts as overridden.
  const auto = autoLod();
  lod.value = LOD_CAPTIONS[item.lod] ? item.lod : auto;
  app.lodManual = lod.value !== auto;
  syncScale(null);
  app.patchBase = patchState();
  refreshPatchSelect();
  invalidate();
}

// Saving, renaming and deleting go to the server: a refusal or a lost
// connection shows as a toast and leaves the lists as they were.
async function stored(action, failure) {
  try { return await action(); } catch (error) { toast(`${failure}: ${error.message}`, 6000); return undefined; }
}

async function savePatchOver() {
  const index = savedIndex();
  const item = patches.list[index];
  if (!item || !mapCtl.selection) return;
  const saved = await stored(() => patches.save(item.name, patchValues()), "Could not save the patch");
  if (saved === undefined) return;
  app.patchChoice = `saved:${saved}`;
  app.patchBase = patchState();
  refreshPatchSelect();
  refresh();
  toast(`Saved patch “${item.name}”.`);
}

$("patch-select").addEventListener("change", async (e) => {
  const value = e.target.value;
  if (value !== "current" && patchDirty() && !(await confirmDiscard("patch", patchName()))) {
    e.target.value = app.patchChoice;
    return;
  }
  if (value === "current") { app.patchChoice = "current"; refreshPatchSelect(); return refresh(); }
  loadPatch(Number(value.slice(6)));
});
$("btn-patch-revert").addEventListener("click", () => loadPatch(savedIndex()));
$("btn-patch-save").addEventListener("click", () => savePatchOver());

function restorePatch() {
  refreshPatchSelect();
  syncTools();
  refresh();
}

function setRotation(value) {
  if (!mapCtl.selection) return;
  const v = ((Number(value) % 360) + 360) % 360;
  if (!Number.isFinite(v)) return;
  mapCtl.setSelection({ ...mapCtl.selection, rotation_deg: Math.round(v * 10) / 10 });
  invalidate();
}
// ── Typed centre and size ────────────────────────────────────────────
// Typing a centre with no patch creates one, of the typed size or 1 km.
const MAX_SIDE_M = 100000;  // max_patch_side_m in config.py
function typedSide(id) {
  const value = Number($(id).value || $(id).placeholder);
  return Number.isFinite(value) && value >= 10 && value <= MAX_SIDE_M ? value : null;
}
function formatCentre(sel) {
  const patch = selectionToPatch(sel);
  return `${patch.center.lat.toFixed(6)}, ${patch.center.lon.toFixed(6)}`;
}
function placePatch({ center, width, height }) {
  if (app.busy) return;
  const current = mapCtl.selection ? selectionToPatch(mapCtl.selection) : null;
  const patch = {
    center: center || current.center,
    width_m: width || (current ? current.width_m : 1000),
    height_m: height || (current ? current.height_m : 1000),
    rotation_deg: current ? current.rotation_deg : 0,
    shape: current ? current.shape : shapeSeg.value || "rectangle",
  };
  if (!current) { app.lodManual = false; setScale(profileScale()); }
  mapCtl.setSelection(patchToSelection(patch), { fit: true });
  if (!app.lodManual) lod.value = autoLod();
  refreshPatchSelect();
  invalidate();
}
function applyCentre() {
  const input = $("centre-input");
  if (!input.value.trim()) return;
  const point = parseLatLon(input.value);
  input.setAttribute("aria-invalid", String(!point));
  if (!point) return toast("Type the centre as latitude, longitude — for example 39.2172, 9.1133.", 5000);
  placePatch({ center: { lon: point.lon, lat: point.lat } });
}
function applySize(id) {
  const input = $(id);
  if (!input.value) return;
  const side = typedSide(id);
  input.setAttribute("aria-invalid", String(!side));
  if (!side) return toast(`A side is from 10 m to ${MAX_SIDE_M / 1000} km.`, 5000);
  if (!mapCtl.selection) return;
  placePatch(id === "width-m-input" ? { width: side } : { height: side });
}
$("centre-input").addEventListener("change", applyCentre);
$("centre-input").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyCentre(); } });
["width-m-input", "height-m-input"].forEach((id) => $(id).addEventListener("change", () => applySize(id)));

// ── Place search ─────────────────────────────────────────────────────
let placeMarker = null;
initPlaceSearch({
  input: $("place-search"),
  list: $("place-results"),
  getNear: () => { const c = mapCtl.map.getCenter(); return { lon: c.lng, lat: c.lat }; },
  onPick: (result) => {
    if (app.view === "3d") setView("map");
    mapCtl.flyToBounds(resultBounds(result));
    if (placeMarker) placeMarker.remove();
    placeMarker = new window.maplibregl.Marker({ color: "#f08c00" }).setLngLat([result.lon, result.lat]).addTo(mapCtl.map);
  },
});
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement && document.activeElement.tagName);
  if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey && !document.querySelector("dialog[open]")) {
    e.preventDefault();
    $("place-search").focus();
  }
});

$("rotation-range").addEventListener("input", (e) => setRotation(e.target.value));
$("rotation-input").addEventListener("change", (e) => setRotation(e.target.value));

function formatLength(m) {
  return m >= 1000 ? `${formatNumber(m / 1000, 2)} km` : `${formatNumber(m, 0)} m`;
}

function patchName() {
  if (app.patchChoice.startsWith("saved:")) {
    const item = patches.list[Number(app.patchChoice.slice(6))];
    if (item) return item.name;
  }
  return null;
}

// ── Print size ───────────────────────────────────────────────────────
function positive(id) {
  const v = Number($(id).value);
  return Number.isFinite(v) && v > 0 ? v : null;
}

function autoLod() { return lodForScale(positive("scale-denominator") || 5000); }

function currentMmPerM() {
  const d = positive("scale-denominator");
  return 1000 / Math.max(1, d || 5000);
}

function syncScale(source) {
  const sel = mapCtl.selection;
  if (!sel) return;
  const size = metersSize(sel);
  let denominator = positive("scale-denominator");
  if (source === "width" && positive("scaled-width-mm")) denominator = size.w * 1000 / positive("scaled-width-mm");
  if (source === "height" && positive("scaled-height-mm")) denominator = size.h * 1000 / positive("scaled-height-mm");
  if (!denominator) return;
  denominator = Math.max(1, denominator);
  if (source !== "denominator") $("scale-denominator").value = Number(denominator.toFixed(source ? 0 : 6));
  if (source !== "width") $("scaled-width-mm").value = Number((size.w * 1000 / denominator).toFixed(1));
  if (source !== "height") $("scaled-height-mm").value = Number((size.h * 1000 / denominator).toFixed(1));
  if (!app.lodManual) lod.value = autoLod();
}
[["scale-denominator", "denominator"], ["scaled-width-mm", "width"], ["scaled-height-mm", "height"]].forEach(([id, source]) => {
  $(id).addEventListener("input", () => { syncScale(source); invalidate({ live: true }); });
  $(id).addEventListener("change", () => syncScale(null));
});

// ── Profiles ─────────────────────────────────────────────────────────
function refreshProfileSelect() {
  const user = profiles.user;
  $("profile-select").replaceChildren(
    el("optgroup", { label: "Built-in" }, ...profiles.builtins.map((b) => el("option", { value: `${BUILTIN}${b.id}`, text: b.name }))),
    ...(user.length ? [el("optgroup", { label: "My profiles" }, ...sortedIndices(user, getSort("profiles")).map((i) => el("option", { value: `user:${user[i].name}`, text: user[i].name })))] : []),
  );
  $("profile-select").value = profiles.selectedId;
}
$("profile-select").addEventListener("change", async (e) => {
  if (profiles.changes.length && !(await confirmDiscard("profile", profiles.selected.name))) {
    e.target.value = profiles.selectedId;
    return;
  }
  profiles.select(e.target.value);
  applyProfileScale({ force: true });
  invalidate();
});
$("btn-settings").addEventListener("click", () => settings.open());
$("btn-revert").addEventListener("click", () => profiles.revert());
$("btn-save-inline").addEventListener("click", () => saveProfileOver());
$("btn-save-as-inline").addEventListener("click", () => saveProfileAs());
$("settings-save-as").addEventListener("click", () => saveProfileAs());

// The patch scale starts from the profile's default: on a profile switch,
// when the default itself is edited, and for a newly drawn area.
let appliedProfileScale = null;
function profileScale() {
  return (profiles.working && profiles.working.scale && profiles.working.scale.default_denominator) || 5000;
}
function setScale(denominator) {
  $("scale-denominator").value = denominator;
  syncScale(null);
}
function applyProfileScale({ force = false } = {}) {
  const value = profileScale();
  if (!force && value === appliedProfileScale) return;
  appliedProfileScale = value;
  setScale(value);
}

profiles.on((event, path) => {
  if (event === "select") refreshProfileSelect();
  applyProfileScale();
  invalidate({ live: event === "change" && isLive(path) });
});

/**
 * Asks for a name to save under; a name already in the list asks before
 * overwriting, and declining returns to the name. Resolves to
 * { name, index } (index -1 for a new entry) or null when cancelled.
 */
async function askSaveName({ title, text = "", value, noun, validate = null, indexOf }) {
  for (;;) {
    const name = await ask({ title, text, value, ok: "Save", validate });
    if (!name) return null;
    const index = indexOf(name);
    if (index < 0) return { name, index };
    if (await ask({ title: `Overwrite ${noun}?`, text: `A ${noun} named “${name}” already exists. Saving will replace it.`,
      ok: "Overwrite", danger: true })) return { name, index };
    value = name;
  }
}

async function saveProfileOver() {
  if (await stored(() => profiles.saveOver(), "Could not save the profile")) toast(`Saved profile “${profiles.selected.name}”.`);
}

async function saveProfileAs() {
  const base = profiles.selected;
  const choice = await askSaveName({
    title: "Save profile", text: "Saved profiles are kept on the PrintPatch server and can be exported as JSON.",
    value: profiles.isBuiltin ? `${base.name} (custom)` : `${base.name} copy`, noun: "profile",
    validate: (text) => profiles.reservedName(text), indexOf: (text) => profiles.indexOf(text),
  });
  if (choice && await stored(() => profiles.saveAs(choice.name).then(() => true), "Could not save the profile")) {
    toast(`Saved profile “${choice.name}”.`);
  }
}

// ── Menus ────────────────────────────────────────────────────────────
initMenus(onMenuAction, (menuId, menu) => {
  const enable = (action, flag) => { menu.querySelector(`[data-action="${action}"]`).disabled = !flag; };
  const sort = getSort(menuId === "patch-menu" ? "patches" : "profiles");
  menu.querySelectorAll("[data-sort]").forEach((item) => item.setAttribute("aria-checked", String(item.dataset.sort === sort)));
  if (menuId === "patch-menu") {
    const saved = app.patchChoice.startsWith("saved:");
    enable("patch-save", patchDirty());
    enable("patch-save-as", Boolean(mapCtl.selection));
    enable("patch-rename", saved);
    enable("patch-delete", saved);
    enable("patch-export", Boolean(mapCtl.selection));
    enable("patch-clear", Boolean(mapCtl.selection) && !app.busy);
  } else {
    const user = !profiles.isBuiltin;
    enable("profile-save", user && profiles.changes.length > 0);
    enable("profile-rename", user);
    enable("profile-delete", user);
  }
});

async function onMenuAction(action) {
  const sortChoice = /^(patch|profile)-sort-(.+)$/.exec(action);
  if (sortChoice) {
    setSort(sortChoice[1] === "patch" ? "patches" : "profiles", sortChoice[2]);
    return sortChoice[1] === "patch" ? refreshPatchSelect() : refreshProfileSelect();
  }
  const index = savedIndex();
  switch (action) {
    case "patch-save": return savePatchOver();
    case "patch-save-as": {
      const choice = await askSaveName({ title: "Save patch", value: patchName() || "My patch", noun: "patch",
        indexOf: (t) => patches.indexOf(t) });
      if (!choice) return;
      const saved = await stored(() => patches.save(choice.name, patchValues()), "Could not save the patch");
      if (saved === undefined) return;
      app.patchChoice = `saved:${saved}`;
      app.patchBase = patchState();
      refreshPatchSelect();
      return toast(`Saved patch “${choice.name}”.`);
    }
    case "patch-rename": {
      const name = await ask({ title: "Rename patch", value: patches.list[index].name, ok: "Rename",
        validate: (t) => patches.nameTaken(t, index) });
      if (!name) return;
      const renamed = await stored(() => patches.rename(index, name), "Could not rename the patch");
      if (renamed !== undefined) { app.patchChoice = `saved:${renamed}`; refreshPatchSelect(); refresh(); }
      return;
    }
    case "patch-delete": {
      const item = patches.list[index];
      if (await ask({ title: "Delete patch?", text: `“${item.name}” will be deleted from the server.`, ok: "Delete", danger: true })
        && await stored(() => patches.remove(index).then(() => true), "Could not delete the patch")) {
        app.patchChoice = "current";
        refreshPatchSelect();
      }
      return;
    }
    case "patch-export":
      return downloadJson({ name: patchName() || "Patch", ...patchValues() }, `${slug(patchName() || "patch")}.json`);
    case "patch-import":
      if (patchDirty() && !(await confirmDiscard("patch", patchName()))) return;
      return $("patch-import-file").click();
    case "patch-clear":
      if (patchDirty() && !(await confirmDiscard("patch", patchName()))) return;
      app.patchChoice = "current";
      app.title = "";
      mapCtl.setSelection(null);
      refreshPatchSelect();
      return invalidate();
    case "profile-save": return saveProfileOver();
    case "profile-save-as": return saveProfileAs();
    case "profile-rename": {
      const index = profiles.selected.index;
      const name = await ask({ title: "Rename profile", value: profiles.selected.name, ok: "Rename",
        validate: (t) => profiles.nameTaken(t, index) });
      if (name) await stored(() => profiles.rename(name), "Could not rename the profile");
      return;
    }
    case "profile-delete":
      if (await ask({ title: "Delete profile?", text: `“${profiles.selected.name}” will be deleted from the server.`, ok: "Delete", danger: true })
        && await stored(() => profiles.remove().then(() => true), "Could not delete the profile")) {
        applyProfileScale({ force: true });
        invalidate();
      }
      return;
    case "profile-export": {
      const doc = profiles.effective();
      return downloadJson(doc, `${slug(doc.name)}.json`);
    }
    case "profile-import":
      if (profiles.changes.length && !(await confirmDiscard("profile", profiles.selected.name))) return;
      return $("profile-import-file").click();
    default:
  }
}

$("patch-import-file").addEventListener("change", async (e) => {
  try {
    const doc = await readJsonFile(e.target);
    if (!doc) return;
    const patch = doc.patch || doc;
    const sel = patchToSelection(patch);
    if (!(sel.east > sel.west)) throw new Error("not a patch file");
    let name = doc.name || "Imported patch";
    for (let n = 2; patches.nameTaken(name); n += 1) name = `${doc.name || "Imported patch"} (${n})`;
    const scale = Number(doc.scale_denominator);
    const index = await patches.save(name, { title: typeof doc.title === "string" ? doc.title : "",
      ...(scale > 0 ? { scale_denominator: scale } : {}), ...(LOD_CAPTIONS[doc.lod] ? { lod: doc.lod } : {}),
      patch: selectionToPatch(sel) });
    loadPatch(index);
    toast(`Imported patch “${name}”.`);
  } catch (error) { toast(`Patch import failed: ${error.message}`, 5000); }
});

$("profile-import-file").addEventListener("change", async (e) => {
  try {
    const doc = await readJsonFile(e.target);
    if (!doc) return;
    const name = await profiles.importDocument(doc);
    applyProfileScale({ force: true });
    invalidate();
    toast(`Imported profile “${name}”.`);
  } catch (error) { toast(`Profile import failed: ${error.message}`, 6000); }
});

// ── Invalidation and refresh ─────────────────────────────────────────
// Changes the approximate 3D model shows without a new extract.
const LIVE_PATHS = ["relief.vertical_exaggeration", "base.thickness_mm", "layers.", "output.part_colors"];
// Land-cover regions are resolved by the server, so turning them on needs a new extract.
const NOT_LIVE = ["layers.landcover"];
const isLive = (path) => Boolean(path) && !NOT_LIVE.includes(path)
  && LIVE_PATHS.some((prefix) => path.startsWith(prefix));

function invalidate({ live = false } = {}) {
  if (app.exact && !app.busy) app.exact.stale = true;
  if (app.extract) app.previewStale = true;  // summary counts and warnings
  if (app.extract && !live) app.approxStale = true;
  if (app.lastExport && !app.busy) { app.lastExport = null; $("sec-export-result").hidden = true; }
  refresh();
}

// A region with map data is ready; the server says when a patch is outside.
function servicesReady() {
  return Boolean(regions && regions.anyReady);
}

function refresh() {
  const sel = mapCtl.selection;
  // Area
  $("area-empty").hidden = Boolean(sel);
  $("area-controls").hidden = !sel;
  const sizeNow = sel ? metersSize(sel) : null;
  for (const [id, value] of [["centre-input", sel ? formatCentre(sel) : ""],
    ["width-m-input", sel ? Math.round(sizeNow.w) : ""], ["height-m-input", sel ? Math.round(sizeNow.h) : ""]]) {
    const input = $(id);
    if (document.activeElement !== input) { input.value = value; input.removeAttribute("aria-invalid"); }
    input.disabled = app.busy;
  }
  if (sel) {
    shapeSeg.value = sel.shape || "rectangle";
    const size = metersSize(sel);
    const rot = Math.round((sel.rotation_deg || 0) * 10) / 10;
    $("rotation-range").value = rot;
    if (document.activeElement !== $("rotation-input")) $("rotation-input").value = rot;
    $("area-readout").replaceChildren(el("b", { text: `${formatLength(size.w)} × ${formatLength(size.h)}` }),
      el("span", { text: `diagonal ${formatLength(size.diag)}` }),
      el("span", { text: `${formatNumber(size.w * size.h / 1e6, 2)} km²` }));
    $("sum-area").textContent = `${formatLength(size.w)} × ${formatLength(size.h)} · ${rot}°`;
  } else $("sum-area").textContent = "no patch";
  ["scaled-width-mm", "scaled-height-mm"].forEach((id) => { $(id).disabled = !sel || app.busy; });
  $("scale-denominator").disabled = app.busy;
  if (sel) syncScale(document.activeElement && document.activeElement.id === "scaled-width-mm" ? "width"
    : document.activeElement && document.activeElement.id === "scaled-height-mm" ? "height" : "denominator");

  // Model
  const entry = profiles.selected;
  if (entry) {
    $("profile-description").textContent = entry.description || "";
    $("profile-description").hidden = !entry.description;
    const n = profiles.changes.length;
    $("modified-strip").hidden = n === 0;
    $("btn-save-inline").hidden = entry.builtin;
    markEdited($("profile-select"), n > 0);
    $("modified-text").textContent = `${n} change${n === 1 ? "" : "s"} from profile`;
    $("sum-model").textContent = `${entry.name}${n ? " (modified)" : ""} · ${{ high: "High", med: "Medium", low: "Low" }[lod.value]}`;
  }
  $("detail-caption").textContent = (app.extract && !app.previewStale
    ? `${formatNumber(app.extract.dem_resolution_m, 1)} m terrain grid · ${LOD_CAPTIONS[lod.value].split(" · ")[1]}`
    : LOD_CAPTIONS[lod.value]) + (app.lodManual ? " · chosen by hand" : " · set by the scale");

  // Print size
  const denom = 1000 / currentMmPerM();
  const check = $("print-check");
  if (sel && profiles.working) {
    const size = metersSize(sel);
    const w = size.w * currentMmPerM(), h = size.h * currentMmPerM();
    const [fw, fh] = printFootprint(w, h, sel.shape || "rectangle");
    const pr = profiles.working.printer;
    const tiling = profiles.working.tiling;
    const bed = `${formatNumber(pr.bed_width_mm, 0)} × ${formatNumber(pr.bed_depth_mm, 0)} mm bed`;
    const fits = Math.max(fw, fh) <= Math.max(pr.bed_width_mm, pr.bed_depth_mm)
      && Math.min(fw, fh) <= Math.min(pr.bed_width_mm, pr.bed_depth_mm);
    const tiles = tileCount(fw, fh, pr, tiling);
    check.className = `check-line ${fits || tiling.join !== "none" ? "ok" : "warn"}`;
    if (fits) {
      check.textContent = `Fits the ${bed} · base ${formatNumber(profiles.working.base.thickness_mm, 1)} mm`;
    } else if (tiling.join !== "none") {
      const how = { butt: "flat joints", pins: "alignment pins", dovetails: "dovetails" }[tiling.join];
      check.textContent = `Larger than the ${bed}: split into ${tiles.n} tiles (${tiles.cols} × ${tiles.rows}) with ${how}, downloaded as a zip`;
    } else {
      check.textContent = `Larger than the ${bed} — reduce the scale, or turn on splitting in Settings › Tiles`;
    }
    $("sum-print").textContent = `1:${formatNumber(denom, 0)} · ${formatNumber(w, 0)} × ${formatNumber(h, 0)} mm`;
  } else {
    check.className = "check-line";
    check.textContent = "";
    $("sum-print").textContent = `1:${formatNumber(denom, 0)}`;
  }

  // Preview
  const ready = servicesReady();
  const previewBtn = $("btn-preview");
  previewBtn.disabled = !sel || !ready || app.busy || Boolean(app.previewJob);
  previewBtn.hidden = Boolean(app.previewJob);
  previewBtn.textContent = !ready && sel ? "Add a region first" : app.extract ? "Update preview" : "Preview on map";
  $("preview-step").classList.toggle("done", Boolean(app.extract) && !app.previewStale);
  $("preview-step").textContent = app.extract && !app.previewStale ? "✓" : "4";
  $("preview-meta").textContent = app.extract ? (app.previewStale ? "out of date" : "up to date") : "";
  $("preview-result").hidden = !app.extract;

  const patchEdited = patchDirty();
  $("patch-modified").hidden = !patchEdited;
  markEdited($("patch-select"), patchEdited);

  syncTitleInput();
  syncFooter();
  syncTools();
  updateViewer();
  scheduleEstimate();
}

// ── Time estimate ────────────────────────────────────────────────────
// Asked again whenever the patch, profile, scale or detail changes, from
// OSM feature counts (cheap even on 100 km). A preview or build estimated
// as very long asks for confirmation first, once per set of settings.

function estimateKey() {
  return mapCtl.selection && servicesReady() && profiles.working ? JSON.stringify(requestBody()) : null;
}

function roughDuration(seconds) {
  if (seconds < 60) return `${Math.max(5, Math.round(seconds / 5) * 5)} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  const hours = seconds / 3600;
  return `${formatNumber(hours, hours < 10 ? 1 : 0)} h`;
}

function scheduleEstimate() {
  const key = estimateKey();
  if (key === estimate.key) return;
  estimate.key = key;
  estimate.result = null;
  estimate.pending = null;
  clearTimeout(estimate.timer);
  renderEstimate();
  if (key) estimate.timer = setTimeout(() => { estimate.pending = fetchEstimate(key); }, 700);
}

async function fetchEstimate(key) {
  let result = null;
  try {
    const response = await fetch("/estimate", { method: "POST", headers: { "Content-Type": "application/json" }, body: key });
    if (response.ok) result = await response.json();
    else {
      const body = await response.json().catch(() => ({}));
      result = { error: typeof body.detail === "string" ? body.detail : `HTTP ${response.status}` };
    }
  } catch { result = { error: "no answer from the server" }; }
  if (estimate.key === key) {
    estimate.result = result;
    renderEstimate();
  }
  return result;
}

function renderEstimate() {
  const line = $("estimate-line");
  const r = estimate.result;
  line.className = `check-line${r && r.level !== "ok" ? " warn" : ""}`;
  if (!estimate.key) line.textContent = "";
  else if (!r) line.textContent = "Estimating the time…";
  else if (r.error) line.textContent = `No time estimate: ${r.error}`;
  else {
    const top = r.parts[0];
    const why = r.level !== "ok" && top ? ` · mostly ${top.label} (${formatNumber(top.count, 0)})` : "";
    line.textContent = `About ${roughDuration(r.preview_s)} to preview, ${roughDuration(r.build_s)} to generate${why}`;
  }
}

async function confirmCost(action) {
  const key = estimateKey();
  if (!key) return true;
  scheduleEstimate();
  if (!estimate.result) {
    clearTimeout(estimate.timer);
    estimate.pending = estimate.pending || fetchEstimate(key);
    await estimate.pending;
  }
  const r = estimate.result;
  if (!r || r.error || r.level !== "very_long" || estimate.confirmed === key) return true;
  const main = r.parts.filter((p) => p.seconds >= 60).slice(0, 3)
    .map((p) => `${p.label} (${formatNumber(p.count, 0)}, about ${roughDuration(p.seconds)})`).join(", ");
  const ok = await ask({
    title: "This will take very long",
    text: `About ${roughDuration(r.preview_s)} to preview and ${roughDuration(r.build_s)} to generate`
      + `${main ? `, mostly ${main}` : ""}. At this size, turning off the layers you can do without`
      + " (or a profile like Terrain Only) is much faster.",
    ok: action === "preview" ? "Preview anyway" : "Generate anyway",
  });
  if (ok) estimate.confirmed = key;
  return Boolean(ok);
}

function syncFooter() {
  const fmt = format.value;
  $("format-hint").textContent = FORMAT_HINTS[fmt];
  $("generate-label").textContent = `Generate & download ${fmt.toUpperCase()}`;
  $("btn-generate").disabled = !mapCtl.selection || !servicesReady() || app.busy;
  $("foot-idle").hidden = app.busy;
  $("foot-busy").hidden = !app.busy;
}

// ── Preview (extract job) ────────────────────────────────────────────
function requestBody() {
  return {
    patch: selectionToPatch(mapCtl.selection),
    lod: lod.value,
    profile: profiles.effective(),
    mm_per_m: currentMmPerM(),
  };
}

// ── Shape, title and print footprint ─────────────────────────────────
const shapeSeg = segmented($("shape-seg"), "shape", (shape) => {
  if (!mapCtl.selection) return;
  mapCtl.setSelection({ ...mapCtl.selection, shape });
  invalidate({ live: true });
});
shapeSeg.value = "rectangle";

// The printed title: the patch's own title, or its name when that is empty.
function currentTitle() {
  return app.title.trim() || patchName() || "";
}
function syncTitleInput() {
  const input = $("title-input");
  if (document.activeElement !== input) input.value = app.title;
  input.placeholder = patchName() ? `${patchName()} (patch name)` : "Printed title (defaults to the patch name)";
}
$("title-input").addEventListener("input", (e) => {
  app.title = e.target.value;
  invalidate({ live: true });
});

// Printed outline plus frame and label band, as the export builds them.
function printFootprint(w, h, shape) {
  let [sw, sh] = [w, h];
  if (shape === "circle") sw = sh = Math.min(w, h);
  if (shape === "hexagon") { const r = Math.min(w / 2, h / Math.sqrt(3)); [sw, sh] = [2 * r, Math.sqrt(3) * r]; }
  const labels = profiles.working.labels;
  const F = labels.frame_width_mm;
  const th = labels.text_height_mm;
  const lines = (labels.title && currentTitle() ? 1 : 0) + (labels.coordinates ? 1 : 0);
  const marks = labels.scale_bar || labels.scale_ratio || labels.north_arrow;
  const anyLabel = lines > 0 || marks;
  const pad = Math.max(2, th * 0.5);
  const band = anyLabel
    ? Math.max(lines ? th + (lines > 1 ? th * 1.1 : 0) : 0, marks ? th * 1.6 : 0) + 2 * pad : 0;
  return [sw + 2 * F, sh + 2 * F + band];
}

function tileCount(w, h, printer, tiling) {
  const bw = printer.bed_width_mm - tiling.margin_mm, bd = printer.bed_depth_mm - tiling.margin_mm;
  const a = [Math.ceil(w / bw), Math.ceil(h / bd)], b = [Math.ceil(w / bd), Math.ceil(h / bw)];
  const [cols, rows] = a[0] * a[1] <= b[0] * b[1] ? a : b;
  return { cols, rows, n: cols * rows };
}

$("btn-preview").addEventListener("click", runPreview);
$("btn-preview-cancel").addEventListener("click", () => app.previewJob && app.previewJob.cancel());

async function runPreview() {
  if (!mapCtl.selection || !(await confirmCost("preview"))) return;
  const info = { body: requestBody(), started: Date.now() };
  followPreview(info, (options) => startJob("extract", info.body, {
    ...options, onStart: (id) => rememberJob("extract", { ...info, id }),
  }));
}

// Runs a preview job to its end; ``start`` starts or resumes it.
async function followPreview(info, start) {
  $("preview-progress").hidden = false;
  $("preview-bar").style.width = "0%";
  $("preview-stage").textContent = "Starting…";
  app.previewJob = start({
    onUpdate: (status) => {
      $("preview-bar").style.width = `${Math.round(status.progress * 100)}%`;
      const running = status.stages.find((s) => s.status === "running");
      $("preview-stage").textContent = running ? `${running.label}…` : status.status === "queued" ? "Waiting…" : "Finishing…";
    },
  });
  refresh();
  try {
    const result = await app.previewJob.done;
    app.extract = result;
    // Settings changed while it ran (or a reloaded page's differ) leave it out of date.
    app.previewStale = JSON.stringify(requestBody()) !== JSON.stringify(info.body);
    app.approxStale = app.previewStale;
    mapCtl.renderPreview(result);
    renderSummary(result.decision_summary);
    const coverage = ((result.stats || {}).osm_diagnostics || {}).coverage;
    if (Number.isFinite(coverage) && coverage < 0.999) {
      toast(`About ${Math.round(100 * (1 - coverage))} % of this patch is outside your regions: features there are missing. Add the region next to it on the Regions page.`, 9000);
    }
  } catch (error) {
    if (!(error instanceof JobCancelledError)) {
      if (error.status === 503) regions.poll();
      toast(`Preview failed: ${error.message}`, 6000);
    }
  } finally {
    rememberJob("extract", null);
    app.previewJob = null;
    $("preview-progress").hidden = true;
    refresh();
  }
}

function renderSummary(summary) {
  const cats = summary.categories || {};
  $("result-chips").replaceChildren(...Object.entries(SUMMARY_LABELS)
    .filter(([key]) => summary.layers[key] && cats[key])
    .map(([key, label]) => el("span", { class: "chip" }, el("b", { text: formatNumber(cats[key].included, 0) }), ` ${label}`)));
  const warnings = summary.warnings.filter((w) => w.severity !== "info");
  const parts = [];
  if (warnings.length) parts.push(`${warnings.length} warning${warnings.length === 1 ? "" : "s"}`);
  if (summary.totals.inferred) parts.push(`${summary.totals.inferred} inferred sizes`);
  if (summary.totals.omitted) parts.push(`${summary.totals.omitted} omitted`);
  $("summary-line").textContent = parts.join(" · ") || "No issues";
  const worst = summary.warnings.some((w) => w.severity === "error") ? "error" : warnings.length ? "warning" : "";
  $("summary-icon").className = `summary-icon ${worst}`;

  const details = $("summary-details");
  const blocks = [];
  if (summary.warnings.length) {
    blocks.push(el("h3", { text: "Notes" }), el("ul", {}, ...summary.warnings.map((w) => el("li", { class: w.severity, text: w.message }))));
  }
  if (summary.omitted.length) {
    blocks.push(el("h3", { text: "Omitted" }), el("ul", {}, ...summary.omitted.map((o) => el("li", { text: `${o.label} (${o.count})` }))));
  }
  if (summary.preview && summary.preview.not_shown.length) {
    blocks.push(el("h3", { text: "Not shown on the map" }), el("ul", {}, ...summary.preview.not_shown.map((t) => el("li", { text: t }))));
  }
  details.replaceChildren(...blocks);
}

$("summary-toggle").addEventListener("click", () => {
  const open = $("summary-toggle").getAttribute("aria-expanded") !== "true";
  $("summary-toggle").setAttribute("aria-expanded", String(open));
  $("summary-details").hidden = !open;
});

// ── Generate & download (export job) ─────────────────────────────────
$("btn-generate").addEventListener("click", () => runExport(format.value));
$("btn-cancel").addEventListener("click", () => app.job && app.job.cancel());

function exportFilename(fmt) {
  const size = metersSize(mapCtl.selection);
  const base = slug(patchName() || profiles.selected.name);
  return `${base}_${Math.round(size.w)}x${Math.round(size.h)}m_1-${Math.round(1000 / currentMmPerM())}.${fmt}`;
}

function setBusy(flag) {
  app.busy = flag;
  document.body.classList.toggle("busy", flag);
  mapCtl.setLocked(flag);
  if (flag) mapCtl.setTool("navigate");
  $("sec-progress").hidden = !flag;
  refresh();
}

const STAGE_ICONS = {
  done: '<svg class="stage-icon" viewBox="0 0 24 24" fill="none" stroke="var(--ok)" stroke-width="2.4"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>',
  running: '<svg class="stage-icon" viewBox="0 0 24 24" fill="none" stroke-width="2.4"><circle cx="12" cy="12" r="9" stroke="var(--border-strong)"/><path d="M12 3a9 9 0 019 9" stroke="var(--accent)"><animateTransform attributeName="transform" type="rotate" from="0 12 12" to="360 12 12" dur="1s" repeatCount="indefinite"/></path></svg>',
  pending: '<svg class="stage-icon" viewBox="0 0 24 24" fill="none" stroke="var(--border-strong)" stroke-width="2.4"><circle cx="12" cy="12" r="9"/></svg>',
};

function renderProgress(status, started) {
  $("progress-bar").style.width = `${Math.round(status.progress * 100)}%`;
  const elapsed = (Date.now() - started) / 1000;
  const remaining = status.progress > 0.05 ? elapsed * (1 - status.progress) / status.progress : null;
  $("progress-time").textContent = `${formatDuration(elapsed)}${remaining !== null ? ` · ~${formatDuration(remaining)} left` : ""}`;
  $("progress-stages").replaceChildren(...status.stages.map((stage) => {
    const icon = el("span");
    icon.innerHTML = STAGE_ICONS[stage.status];
    let meta = "";
    if (stage.cached) meta = "cached";
    else if (stage.status === "running" && stage.total) meta = `${stage.done} / ${stage.total}`;
    else if (stage.status === "done" && stage.seconds >= 0.1) meta = `${formatNumber(stage.seconds, 1)} s`;
    const li = el("li", { class: stage.status },
      el("div", { class: "stage-row" }, icon.firstChild, el("span", { class: "stage-name", text: stage.label }),
        el("span", { class: "stage-meta", text: meta })));
    if (stage.status === "running" && stage.total) {
      li.append(el("div", { class: "bar sub-bar" }, el("div", { class: "bar-fill", style: `width:${Math.round(100 * stage.done / stage.total)}%` })));
    }
    return li;
  }));
}

async function runExport(fmt, { quiet = false } = {}) {
  if (!mapCtl.selection || app.busy || !(await confirmCost("generate"))) return;
  const body = { ...requestBody(), format: fmt, title: profiles.working.labels.title ? currentTitle() || null : null };
  const info = { body, format: fmt, filename: exportFilename(fmt), started: Date.now() };
  await followExport(info, (options) => startJob("export", body, {
    ...options, onStart: (id) => rememberJob("export", { ...info, id }),
  }), { quiet });
}

// Runs an export job to its end and downloads the file; ``start`` starts or
// resumes it.
async function followExport(info, start, { quiet = false } = {}) {
  const { format: fmt, started } = info;
  let filename = info.filename;
  $("progress-title").textContent = `Generating ${fmt.toUpperCase()}`;
  renderProgress({ progress: 0, stages: [] }, started);
  setBusy(true);
  app.job = start({ onUpdate: (s) => renderProgress(s, started) });
  let outcome;
  try {
    const result = await app.job.done;
    if (result.filename.endsWith(".zip")) filename = filename.replace(/\.[a-z0-9]+$/, `_${fmt}_tiles.zip`);
    const url = `${result.download_url}?as=${encodeURIComponent(filename)}`;
    downloadUrl(url, filename);
    app.lastExport = { result, format: fmt, filename, url, seconds: (Date.now() - started) / 1000 };
    app.exact = { key: result.stats.model_key, triangles: result.stats.total_triangles || 0, stale: false, patch: info.body.patch };
    if (app.view === "3d") app.model = "exact";
    outcome = { kind: "ok" };
  } catch (error) {
    outcome = error instanceof JobCancelledError
      ? { kind: "cancelled", seconds: (Date.now() - started) / 1000 }
      : { kind: "error", error };
    if (outcome.kind === "error" && error.status === 503) regions.poll();
  } finally {
    rememberJob("export", null);
    app.job = null;
    setBusy(false);
  }
  renderExportResult(outcome);
  $("sec-export-result").scrollIntoView({ block: "nearest", behavior: "smooth" });
  if (!quiet && outcome.kind === "ok") toast(`${fmt.toUpperCase()} downloaded.`);
}

// ── Jobs that outlive the page ───────────────────────────────────────
// The running preview and export are kept in the browser, so a reloaded
// page follows them again (and still downloads the file) instead of leaving
// them to run unseen. The server cancels a job no page polls any more.
const RUNNING_KEY = "pp-running-jobs";

function rememberJob(kind, info) {
  const all = storageGet(RUNNING_KEY, {});
  if (info) all[kind] = info; else delete all[kind];
  storageSet(RUNNING_KEY, all);
}

// Puts the job's area, scale and detail back, as the page lost them.
function showJobArea(body) {
  app.patchChoice = "current";
  mapCtl.setSelection(patchToSelection(body.patch), { fit: true });
  $("scale-denominator").value = Number((1000 / body.mm_per_m).toFixed(6));
  syncScale(null);
  if (LOD_CAPTIONS[body.lod]) {
    lod.value = body.lod;
    app.lodManual = body.lod !== autoLod();
  }
  refreshPatchSelect();
}

function resumeJobs() {
  const running = storageGet(RUNNING_KEY, {});
  const valid = (info) => info && typeof info.id === "string" && info.body && info.body.patch;
  if (valid(running.extract) || valid(running.export)) showJobArea((valid(running.export) ? running.export : running.extract).body);
  if (valid(running.extract)) {
    followPreview(running.extract, (options) => resumeJob("extract", running.extract.id, options));
  } else rememberJob("extract", null);
  if (valid(running.export)) {
    toast("Following the model generated before the page was reloaded.", 5000);
    followExport(running.export, (options) => resumeJob("export", running.export.id, options));
  } else rememberJob("export", null);
}

function renderExportResult(outcome) {
  const box = $("export-result");
  const section = $("sec-export-result");
  section.hidden = false;
  if (outcome.kind === "cancelled") {
    box.replaceChildren(el("div", { class: "result-card neutral" }, el("div", { class: "body" },
      el("span", { class: "title", text: "Cancelled" }),
      el("span", { text: `Stopped after ${formatDuration(outcome.seconds)}. Nothing was downloaded.` }))));
    return;
  }
  if (outcome.kind === "error") {
    const singleSolid = outcome.error.status === 422 && outcome.error.detail && outcome.error.detail.mesh_validation;
    box.replaceChildren(el("div", { class: "result-card err" }, el("div", { class: "body" },
      el("span", { class: "title", text: singleSolid ? "Merged solid failed validation" : "Generation failed" }),
      el("span", { text: outcome.error.message }),
      singleSolid ? el("button", { type: "button", class: "link-btn", onclick: () => settings.open("output") },
        "Open settings › Output & assembly") : null,
      el("a", { class: "link-btn", href: "/manual/printing.html#generation-failed" }, "Troubleshooting"))));
    return;
  }
  const { result, format: fmt, filename, url, seconds } = app.lastExport;
  const stats = result.stats || {};
  const size = stats.model_size_mm;
  const validation = stats.mesh_validation || {};
  const other = ["3mf", "stl", "obj"].filter((f) => f !== fmt);
  box.replaceChildren(
    el("div", { class: "result-card ok" }, el("div", { class: "body" },
      el("span", { class: "title", text: "Downloaded" }),
      el("span", { class: "file", text: filename }),
      el("div", { class: "row" },
        el("button", { type: "button", class: "link-btn", onclick: () => downloadUrl(url, filename) }, "Download again"),
        el("span", { class: "muted", text: "·" }),
        el("button", { type: "button", class: "link-btn", onclick: () => { app.model = "exact"; setView("3d"); } }, "View in 3D")))),
    el("dl", { class: "kv" },
      size ? [el("dt", { text: "Size" }), el("dd", { text: `${size.map((v) => formatNumber(v, 1)).join(" × ")} mm` })] : null,
      el("dt", { text: "Triangles" }), el("dd", { text: `${formatNumber((stats.total_triangles || 0) / 1e6, 2)} M · ${formatNumber(result.bytes / 1e6, 1)} MB` }),
      el("dt", { text: "Mesh check" }), el("dd", { text: validation.watertight === true ? "watertight" : validation.watertight === false ? "not watertight" : `${validation.connected_components ?? "?"} parts` }),
      el("dt", { text: "Took" }), el("dd", { text: `${formatNumber(seconds, 1)} s${stats.mesh_cache_hit ? " (reused)" : stats.model_cache_hit ? " (model reused, finishing only)" : ""}` })),
    ...[geometryErrors(stats.geometry_errors)].filter(Boolean),
    el("p", { class: "small muted also" }, "Also download as ",
      ...other.flatMap((f, i) => [i ? " · " : "", el("button", { type: "button", class: "link-btn", onclick: () => runExport(f) }, f.toUpperCase())]),
      " (reuses this model)"),
  );
}

// Geometry the build could not use: features left out, or built a simpler way.
function geometryErrors(report) {
  if (!report || !(report.dropped + report.fallback)) return null;
  const parts = [];
  if (report.dropped) parts.push(`${report.dropped} left out`);
  if (report.fallback) parts.push(`${report.fallback} built a simpler way`);
  const stages = Object.entries(report.by_stage)
    .map(([stage, counts]) => `${stage} ${counts.dropped + counts.fallback}`).join(", ");
  return el("details", { class: "geometry-errors small" },
    el("summary", { class: report.dropped ? "warning" : "" }, `Geometry errors: ${parts.join(", ")}`),
    el("p", { class: "muted" }, `By stage: ${stages}. Examples (`,
      el("a", { href: "/manual/printing.html#geometry-errors" }, "what this means"), "):"),
    el("ul", {}, ...report.examples.map((e) => el("li", {
      text: `${e.stage}${e.feature ? ` · ${e.feature}` : ""} · ${e.outcome === "dropped" ? "left out" : "simpler"}: ${e.reason}`,
    }))));
}

// ── Regions ──────────────────────────────────────────────────────────
let coverageKey = "";
regions = createRegions({
  onChange: (view) => {
    const key = view.regions.map((r) => `${r.id}:${r.state}`).join(",");
    if (key !== coverageKey) {
      coverageKey = key;
      fetch("/regions/coverage").then((r) => r.json()).then((data) => mapCtl.setCoverage(data)).catch(() => {});
    }
    refresh();
  },
  onShowMap: () => { mapCtl.map.resize(); },
});

// ── Start ────────────────────────────────────────────────────────────
patches.on(() => refreshPatchSelect());
patches.load().catch((error) => toast(`Saved patches could not be loaded: ${error.message}`, 6000));
const profilesLoaded = profiles.load().then(() => { refreshProfileSelect(); refresh(); })
  .catch((error) => toast(`Could not load profiles: ${error.message}`, 8000));
Promise.all([profilesLoaded, mapIsReady]).then(resumeJobs);
refreshPatchSelect();
syncTools();
// The first start has no region yet: open on the Regions page.
fetch("/regions").then((r) => r.json()).then((view) => {
  if (view.first_run) regions.show();
  else regions.poll();
}).catch(() => regions.poll());

// Exposed for debugging in the console.
window.printpatch = { app, profiles, patches, mapCtl, regions, clone };
