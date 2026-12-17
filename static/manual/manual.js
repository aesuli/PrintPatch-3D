// The manual's shared frame: the page list (the one place to add a page),
// the side navigation, the contents of the current page and the theme.
// A classic script loaded in <head>, so the theme applies before first paint.

(() => {
  const PAGES = [
    ["index.html", "Overview"],
    ["map.html", "The map screen"],
    ["settings.html", "Model settings"],
    ["printing.html", "Files & printing"],
    ["regions.html", "Regions"],
    ["credits.html", "License & credits"],
  ];

  // Inside the app's manual panel (help.js): a bar of pages replaces the
  // header and side contents, and outside links open a tab of their own.
  const embedded = window.self !== window.top;
  if (embedded) {
    document.documentElement.classList.add("embedded");
    // Esc reaches this page, not the app's panel: ask the app to close it.
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") window.parent.postMessage("pp-manual-close", location.origin);
    });
  }

  // The app's theme choice (ui.js keeps it under the same key).
  try {
    const theme = localStorage.getItem("pp-theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
  } catch (_) { /* private mode */ }

  function element(tag, attrs, text) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (text) node.textContent = text;
    return node;
  }

  // Contents of this page from its h2 headings (h3 below them), rebuilt
  // when a page adds headings itself (the settings reference).
  function buildContents(nav, link) {
    const old = nav.querySelector(".toc");
    if (old) old.remove();
    const heads = [...document.querySelectorAll("main.manual-main h2[id], main.manual-main h3[id]")]
      .filter((h) => !h.closest(".setting"));
    if (!heads.length) return;
    const list = element("ul", { class: "toc" });
    let sub = null;
    heads.forEach((h) => {
      const item = element("li", {});
      item.append(element("a", { href: `#${h.id}` }, h.dataset.toc || h.textContent));
      if (h.tagName === "H2") { list.append(item); sub = null; } else {
        if (!sub) { sub = element("ul", {}); (list.lastElementChild || list).append(sub); }
        sub.append(item);
      }
    });
    link.after(list);
  }

  function init() {
    const nav = document.getElementById("manual-nav");
    if (!nav) return;
    const here = location.pathname.split("/").pop() || "index.html";
    let current = null;
    PAGES.forEach(([file, title]) => {
      const link = element("a", { href: file, class: "page" }, title);
      if (file === here) { link.setAttribute("aria-current", "page"); current = link; }
      nav.append(link);
    });
    if (embedded) {
      document.querySelectorAll('a[href^="http"]').forEach((a) => { a.target = "_blank"; a.rel = "noopener"; });
    }
    if (current && !embedded) {
      buildContents(nav, current);
      document.addEventListener("manual:contents", () => buildContents(nav, current));
    }
    // Next page at the bottom.
    const index = PAGES.findIndex(([file]) => file === here);
    const main = document.querySelector("main.manual-main");
    if (main && index >= 0 && index < PAGES.length - 1) {
      const [file, title] = PAGES[index + 1];
      const next = element("p", { class: "next-page" });
      next.append(element("a", { href: file }, `Next: ${title} →`));
      main.append(next);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
