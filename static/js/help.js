// The manual in a panel over the app: any plain click on a /manual/ link
// opens it there, so the app keeps its state; × or Esc closes it. A click
// with a modifier (or the middle button) still opens a normal tab.

import { $ } from "./ui.js";

export function initHelp() {
  const panel = $("help-panel");
  const frame = $("help-frame");

  function open(url) {
    const target = new URL(url, location.href);
    const current = frame.getAttribute("src") ? new URL(frame.contentWindow.location.href) : null;
    if (!current || current.pathname !== target.pathname) frame.src = target.href;
    else if (current.hash !== target.hash) frame.contentWindow.location.replace(target.href);
    else syncTheme();
    if (!panel.open) panel.showModal();
    frame.focus();
  }

  // The manual reads the theme when it loads; follow a change made since.
  function syncTheme() {
    const doc = frame.contentDocument;
    if (!doc) return;
    const theme = document.documentElement.dataset.theme;
    if (theme) doc.documentElement.dataset.theme = theme;
    else delete doc.documentElement.dataset.theme;
  }
  frame.addEventListener("load", syncTheme);

  document.addEventListener("click", (event) => {
    const link = event.target.closest && event.target.closest('a[href^="/manual/"]');
    if (!link || event.defaultPrevented || event.button !== 0
      || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    open(link.getAttribute("href"));
  });

  $("help-close").addEventListener("click", () => panel.close());
  $("help-new-tab").addEventListener("click", () => {
    window.open(frame.contentWindow.location.href, "_blank", "noopener");
    panel.close();
  });
  // Esc pressed inside the manual (manual.js sends it).
  window.addEventListener("message", (event) => {
    if (event.origin === location.origin && event.data === "pp-manual-close" && panel.open) panel.close();
  });
  // A click on the backdrop (outside the panel) closes it too.
  panel.addEventListener("click", (event) => { if (event.target === panel) panel.close(); });
}
