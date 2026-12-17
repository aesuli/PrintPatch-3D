// Profiles (rendering settings) and saved patches, kept on the server
// (/library); the stores hold the lists as last loaded or saved.
//
// The selected profile is the *base*; the settings dialog edits a *working*
// copy. Differences between the two are "changes from profile". A saved
// profile's id is "user:" and its name.

import { storageGet, storageSet } from "./ui.js";

const SELECTED_KEY = "pp-selected-profile";
// Lists kept in the browser before the server library (owner: start empty).
try { ["pp-profiles-v2", "printpatch-saved-selections-v1"].forEach((key) => localStorage.removeItem(key)); } catch (_) { /* private mode */ }
const SORT_KEY = "pp-list-sort";
export const BUILTIN = "builtin:";

// ── List order ───────────────────────────────────────────────────────
// Saved patches and profiles carry `saved_at` (ms since epoch); the lists
// can be shown by name or by that date, either way round. The choice per
// list is remembered in the browser.
export const SORTS = ["name:asc", "name:desc", "date:desc", "date:asc"];

export function getSort(list) {
  const value = storageGet(SORT_KEY, {})[list];
  return SORTS.includes(value) ? value : "name:asc";
}

export function setSort(list, value) {
  if (!SORTS.includes(value)) return;
  storageSet(SORT_KEY, { ...storageGet(SORT_KEY, {}), [list]: value });
}

/** Store indices of `items`, in the order `sort` shows them. */
export function sortedIndices(items, sort) {
  const [by, dir] = sort.split(":");
  const sign = dir === "desc" ? -1 : 1;
  const byName = (a, b) => items[a].name.localeCompare(items[b].name, undefined, { sensitivity: "base", numeric: true });
  return items.map((_, i) => i).sort((a, b) => {
    const order = by === "date" ? (items[a].saved_at || 0) - (items[b].saved_at || 0) || byName(a, b) : byName(a, b);
    return sign * order || a - b;
  });
}

// ── Server library ───────────────────────────────────────────────────
async function libraryItems(kind) {
  const response = await fetch(`/library/${kind}`);
  if (!response.ok) throw new Error(`could not load saved ${kind}`);
  return (await response.json()).items;
}

/** ``save`` {entry}, ``rename`` {name, to} or ``delete`` {name}; resolves to {items, index}. */
async function libraryAction(kind, action, body) {
  const response = await fetch(`/library/${kind}/${action}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `the server refused (${response.status})`);
  return data;
}

export function clone(value) { return JSON.parse(JSON.stringify(value)); }

export function getPath(object, path) {
  return path.split(".").reduce((node, key) => (node == null ? undefined : node[key]), object);
}

export function setPath(object, path, value) {
  const keys = path.split(".");
  const last = keys.pop();
  const parent = keys.reduce((node, key) => (node[key] ??= {}), object);
  parent[last] = value;
}

function isPlainObject(value) { return value && typeof value === "object" && !Array.isArray(value); }

/** Leaf paths whose values differ (dict entries count individually). */
export function diffPaths(a, b, prefix = "") {
  const keys = new Set([...Object.keys(a || {}), ...Object.keys(b || {})]);
  const out = [];
  for (const key of keys) {
    if (!prefix && ["name", "description", "schema_version"].includes(key)) continue;
    const path = prefix ? `${prefix}.${key}` : key;
    const left = a ? a[key] : undefined;
    const right = b ? b[key] : undefined;
    if (isPlainObject(left) || isPlainObject(right)) out.push(...diffPaths(left || {}, right || {}, path));
    else if (JSON.stringify(left) !== JSON.stringify(right)) out.push(path);
  }
  return out;
}

class Emitter {
  constructor() { this.listeners = new Set(); }
  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit(...args) { this.listeners.forEach((fn) => fn(...args)); }
}

export class ProfileStore extends Emitter {
  constructor() {
    super();
    this.builtins = [];   // [{id, name, description, profile}]
    this.saved = [];      // saved profile documents, from the server
    this.schema = null;
    this.selectedId = storageGet(SELECTED_KEY, `${BUILTIN}default`);
    this.base = null;
    this.working = null;
  }

  async load() {
    const [catalogue, schema, saved] = await Promise.all([
      fetch("/profiles").then((r) => r.json()),
      fetch("/profiles/schema").then((r) => r.json()),
      libraryItems("profiles"),
    ]);
    this.builtins = catalogue.profiles;
    this.saved = saved;
    this.schema = schema;
    if (!this.lookup(this.selectedId)) this.selectedId = `${BUILTIN}default`;
    this.select(this.selectedId);
  }

  get user() { return this.saved; }

  lookup(id) {
    if (id.startsWith(BUILTIN)) {
      const item = this.builtins.find((b) => `${BUILTIN}${b.id}` === id);
      return item ? { ...item, id, builtin: true } : null;
    }
    const index = this.user.findIndex((p) => `user:${p.name}` === id);
    const profile = this.user[index];
    return profile ? { id, name: profile.name, description: profile.description, profile, builtin: false, index } : null;
  }

  get selected() { return this.lookup(this.selectedId); }
  get isBuiltin() { return this.selectedId.startsWith(BUILTIN); }
  get changes() { return this.base && this.working ? diffPaths(this.base, this.working) : []; }

  /** Default values for any path (from the Default built-in). */
  defaultValue(path) {
    const item = this.builtins.find((b) => b.id === "default");
    return item ? getPath(item.profile, path) : undefined;
  }

  select(id) {
    const entry = this.lookup(id) || this.lookup(`${BUILTIN}default`);
    this.selectedId = entry.id || id;
    storageSet(SELECTED_KEY, this.selectedId);
    // saved_at is list bookkeeping, not part of the profile document.
    const { saved_at: _, ...profile } = entry.profile;
    this.base = clone(profile);
    this.working = clone(profile);
    this.emit("select");
  }

  set(path, value) {
    setPath(this.working, path, value);
    this.emit("change", path);
  }

  reset(paths) {
    for (const path of paths) setPath(this.working, path, clone(getPath(this.base, path)));
    this.emit("change", null);
  }

  revert() { this.working = clone(this.base); this.emit("change", null); }

  /** The document sent to the server: the working copy, renamed if edited. */
  effective() {
    const doc = clone(this.working);
    if (this.isBuiltin && this.changes.length) {
      doc.name = `${this.base.name} (modified)`;
      doc.description = "";
    }
    return doc;
  }

  /** Refuses built-in names, which a saved profile can never replace. */
  reservedName(name) {
    const wanted = name.trim().toLowerCase();
    return this.builtins.some((b) => b.name.toLowerCase() === wanted) ? "That is a built-in profile name." : null;
  }

  /** Index of the saved profile with this name (case ignored), or -1. */
  indexOf(name) {
    const wanted = name.trim().toLowerCase();
    return this.user.findIndex((p) => p.name.toLowerCase() === wanted);
  }

  nameTaken(name, exceptIndex = -1) {
    const index = this.indexOf(name);
    return this.reservedName(name) || (index >= 0 && index !== exceptIndex ? "A profile with that name exists." : null);
  }

  /** Saves the working copy under ``name`` (replacing a profile of that name). */
  async saveAs(name) {
    const entry = { ...clone(this.working), name, description: this.isBuiltin ? "" : (this.working.description || "") };
    const data = await libraryAction("profiles", "save", { entry });
    this.saved = data.items;
    this.select(`user:${data.items[data.index].name}`);
  }

  async saveOver() {
    const entry = this.selected;
    if (!entry || entry.builtin) return false;
    const data = await libraryAction("profiles", "save", { entry: { ...clone(this.working), name: entry.name } });
    this.saved = data.items;
    this.select(this.selectedId);
    return true;
  }

  async rename(name) {
    const entry = this.selected;
    if (!entry || entry.builtin) return;
    const data = await libraryAction("profiles", "rename", { name: entry.name, to: name });
    this.saved = data.items;
    const renamed = data.items[data.index].name;
    this.selectedId = `user:${renamed}`;
    storageSet(SELECTED_KEY, this.selectedId);
    this.base.name = this.working.name = renamed;
    this.emit("select");
  }

  async remove() {
    const entry = this.selected;
    if (!entry || entry.builtin) return;
    const data = await libraryAction("profiles", "delete", { name: entry.name });
    this.saved = data.items;
    this.select(`${BUILTIN}default`);
  }

  /** Saves an imported profile document (the server validates it) under a free name. */
  async importDocument(document) {
    if (!document || typeof document !== "object" || typeof document.name !== "string") throw new Error("not a profile file");
    const { saved_at: _, ...profile } = document;
    let name = profile.name.trim() || "Imported profile";
    for (let n = 2; this.nameTaken(name); n += 1) name = `${profile.name.trim() || "Imported profile"} (${n})`;
    const data = await libraryAction("profiles", "save", { entry: { ...profile, name } });
    this.saved = data.items;
    this.select(`user:${data.items[data.index].name}`);
    return name;
  }
}

export class PatchStore extends Emitter {
  constructor() { super(); this.items = []; }

  async load() {
    this.items = (await libraryItems("patches")).filter((item) => item && item.name && validPatch(item.patch));
    this.emit();
  }

  get list() { return this.items; }

  _update(data) { this.items = data.items; this.emit(); return data.index; }

  /**
   * Saves a patch under ``name`` (replacing a patch of that name); resolves
   * to its index. ``values`` is { title, scale_denominator, lod, patch }.
   */
  async save(name, values) { return this._update(await libraryAction("patches", "save", { entry: { name, ...values } })); }
  async rename(index, name) { return this._update(await libraryAction("patches", "rename", { name: this.items[index].name, to: name })); }
  async remove(index) { this._update(await libraryAction("patches", "delete", { name: this.items[index].name })); }
  /** Index of the saved patch with this name (case ignored), or -1. */
  indexOf(name) {
    const wanted = name.trim().toLowerCase();
    return this.items.findIndex((item) => item.name.toLowerCase() === wanted);
  }
  nameTaken(name, except = -1) {
    const index = this.indexOf(name);
    return index >= 0 && index !== except ? "A patch with that name exists." : null;
  }
}

export function validPatch(value) {
  return Boolean(value && value.center
    && Number.isFinite(value.center.lon) && Number.isFinite(value.center.lat)
    && value.width_m > 0 && value.height_m > 0
    && Number.isFinite(value.rotation_deg));
}
