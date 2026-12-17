// Small UI building blocks shared by the app: theme, toast, menus, the
// name/confirm dialog, segmented controls, downloads.

export const $ = (id) => document.getElementById(id);

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function storageGet(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch (_) {
    return fallback;
  }
}

export function storageSet(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* private mode */ }
}

// ── Theme ────────────────────────────────────────────────────────────
const themeListeners = new Set();

export function currentTheme() {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "light" || explicit === "dark") return explicit;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function onThemeChange(fn) { themeListeners.add(fn); }

function setThemeChoice(choice) {
  if (choice === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
  try {
    if (choice === "system") localStorage.removeItem("pp-theme");
    else localStorage.setItem("pp-theme", choice);
  } catch (_) { /* ignore */ }
  syncThemeButtons();
  themeListeners.forEach((fn) => fn(currentTheme()));
}

function syncThemeButtons() {
  const choice = document.documentElement.dataset.theme || "system";
  document.querySelectorAll("[data-theme-choice]").forEach((button) => {
    button.setAttribute("aria-checked", String(button.dataset.themeChoice === choice));
  });
}

export function initTheme() {
  document.querySelectorAll("[data-theme-choice]").forEach((button) => {
    button.addEventListener("click", () => setThemeChoice(button.dataset.themeChoice));
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (!document.documentElement.dataset.theme) themeListeners.forEach((fn) => fn(currentTheme()));
  });
  syncThemeButtons();
}

// ── Toast ────────────────────────────────────────────────────────────
let toastTimer = null;
export function toast(message, ms = 3500) {
  const node = $("toast");
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, ms);
}

// ── Segmented controls ───────────────────────────────────────────────
export function segmented(container, attr, onChange) {
  const buttons = [...container.querySelectorAll(`[data-${attr}]`)];
  const api = {
    get value() {
      const on = buttons.find((b) => b.getAttribute("aria-checked") === "true");
      return on ? on.dataset[attr] : null;
    },
    set value(v) {
      buttons.forEach((b) => b.setAttribute("aria-checked", String(b.dataset[attr] === v)));
    },
    set disabled(flag) { buttons.forEach((b) => { b.disabled = flag; }); },
  };
  buttons.forEach((button) => button.addEventListener("click", () => {
    if (api.value === button.dataset[attr]) return;
    api.value = button.dataset[attr];
    onChange(api.value);
  }));
  return api;
}

// ── Menus ────────────────────────────────────────────────────────────
let openMenu = null;

function closeMenu() {
  if (!openMenu) return;
  openMenu.menu.hidden = true;
  openMenu.trigger.setAttribute("aria-expanded", "false");
  openMenu = null;
}

export function initMenus(onAction, beforeOpen) {
  document.querySelectorAll("[data-menu]").forEach((trigger) => {
    const menu = $(trigger.dataset.menu);
    trigger.setAttribute("aria-expanded", "false");
    trigger.addEventListener("click", (event) => {
      event.stopPropagation();
      if (openMenu && openMenu.menu === menu) return closeMenu();
      closeMenu();
      beforeOpen && beforeOpen(menu.id, menu);
      const rect = trigger.getBoundingClientRect();
      menu.hidden = false;
      const width = menu.offsetWidth;
      menu.style.top = `${rect.bottom + 6}px`;
      menu.style.left = `${Math.max(8, rect.right - width)}px`;
      trigger.setAttribute("aria-expanded", "true");
      openMenu = { menu, trigger };
      const first = menu.querySelector("button:not(:disabled)");
      first && first.focus();
    });
    menu.addEventListener("click", (event) => {
      const item = event.target.closest("[data-action]");
      if (!item || item.disabled) return;
      closeMenu();
      onAction(item.dataset.action);
    });
  });
  document.addEventListener("click", (event) => {
    if (openMenu && !openMenu.menu.contains(event.target)) closeMenu();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && openMenu) {
      const trigger = openMenu.trigger;
      closeMenu();
      trigger.focus();
    }
  });
  window.addEventListener("resize", closeMenu);
}

// ── Ask dialog (name entry / confirmation) ───────────────────────────
/**
 * Resolves to the entered string (input mode), true (confirm mode), or null
 * when cancelled. ``validate`` may return an error message to keep it open.
 */
export function ask({ title, text = "", value = null, ok = "OK", danger = false, validate = null }) {
  const dialog = $("ask-dialog");
  const input = $("ask-input");
  const error = $("ask-error");
  const okButton = $("ask-ok");
  $("ask-title").textContent = title;
  $("ask-text").textContent = text;
  $("ask-text").hidden = !text;
  const wantsInput = value !== null;
  input.hidden = !wantsInput;
  input.value = wantsInput ? value : "";
  error.hidden = true;
  okButton.textContent = ok;
  okButton.classList.toggle("danger", danger);
  okButton.classList.toggle("primary", !danger);
  return new Promise((resolve) => {
    const finish = (result) => {
      $("ask-form").removeEventListener("submit", submit);
      $("ask-cancel").removeEventListener("click", cancel);
      dialog.removeEventListener("cancel", cancel);
      dialog.close();
      resolve(result);
    };
    const submit = (event) => {
      event.preventDefault();
      if (!wantsInput) return finish(true);
      const text = input.value.trim();
      const problem = !text ? "A name is required." : (validate ? validate(text) : null);
      if (problem) {
        error.textContent = problem;
        error.hidden = false;
        return;
      }
      finish(text);
    };
    const cancel = (event) => { event && event.preventDefault(); finish(null); };
    $("ask-form").addEventListener("submit", submit);
    $("ask-cancel").addEventListener("click", cancel);
    dialog.addEventListener("cancel", cancel);
    dialog.showModal();
    if (wantsInput) { input.focus(); input.select(); } else okButton.focus();
  });
}

// ── Files ────────────────────────────────────────────────────────────
export function downloadUrl(url, filename) {
  const anchor = el("a", { href: url, download: filename || "" });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}

export function downloadJson(value, filename) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  downloadUrl(url, filename);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function slug(text) {
  return (text || "untitled").replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").toLowerCase() || "untitled";
}

export function readJsonFile(input) {
  return new Promise((resolve, reject) => {
    const file = input.files && input.files[0];
    input.value = "";
    if (!file) return resolve(null);
    file.text().then((text) => {
      try { resolve(JSON.parse(text)); } catch (error) { reject(new Error("the file is not valid JSON")); }
    }, reject);
  });
}

export function formatNumber(value, digits = 2) {
  if (!Number.isFinite(value)) return "—";
  return Number(value.toFixed(digits)).toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "";
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
