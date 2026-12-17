// Place search over the map: names in the downloaded regions (/places), or
// a typed "lat, lon". Arrow keys move through the results, Enter goes to the
// chosen one, Escape closes the list.

import { el } from "./ui.js";

const KIND_LABELS = {
  city: "City", town: "Town", village: "Village", hamlet: "Hamlet", suburb: "Suburb",
  quarter: "Quarter", neighbourhood: "Neighbourhood", island: "Island", islet: "Islet",
  locality: "Locality", peak: "Peak", volcano: "Volcano", street: "Street", water: "Water",
  railway: "Railway", building: "Building", area: "Area",
};

// Half the side of the box shown for a place mapped as a point, in degrees.
const POINT_SPAN = { city: 0.05, town: 0.03, village: 0.012, island: 0.03, suburb: 0.012 };

/** "39.2172, 9.1133" or "39.2172 9.1133" as {lat, lon}, else null. */
export function parseLatLon(text) {
  const match = /^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$/.exec(text);
  if (!match) return null;
  const lat = Number(match[1]), lon = Number(match[2]);
  return Math.abs(lat) < 85 && Math.abs(lon) <= 180 ? { lat, lon } : null;
}

/** The box to show for a result: its own, or one around a point. */
export function resultBounds(result) {
  const [west, south, east, north] = result.bbox;
  const pad = east - west < 1e-4 && north - south < 1e-4 ? (POINT_SPAN[result.kind] || 0.004) : 0;
  return { west: west - pad, south: south - pad, east: east + pad, north: north + pad };
}

export function initPlaceSearch({ input, list, getNear, onPick }) {
  let results = [];
  let active = -1;
  let timer = null;
  let request = null;

  function close() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    active = -1;
  }

  function show(items, note = "") {
    results = items;
    active = items.length ? 0 : -1;
    list.replaceChildren(
      ...items.map((item, index) => el("li", {
        id: `place-${index}`, role: "option", "aria-selected": String(index === active),
        onmousedown: (event) => { event.preventDefault(); pick(index); },
      },
      el("span", { class: "place-name", text: item.name_en ? `${item.name} · ${item.name_en}` : item.name }),
      el("span", { class: "place-meta", text: item.meta || [KIND_LABELS[item.kind] || item.kind, item.region].filter(Boolean).join(" · ") }))),
      ...(note ? [el("li", { class: "note", role: "presentation", text: note })] : []),
    );
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    highlight();
  }

  function highlight() {
    list.querySelectorAll("[role=option]").forEach((option, index) => {
      option.setAttribute("aria-selected", String(index === active));
      if (index === active) option.scrollIntoView({ block: "nearest" });
    });
    if (active >= 0) input.setAttribute("aria-activedescendant", `place-${active}`);
    else input.removeAttribute("aria-activedescendant");
  }

  function pick(index) {
    const result = results[index];
    if (!result) return;
    input.value = result.name;
    close();
    onPick(result);
  }

  async function search() {
    const text = input.value.trim();
    if (request) request.abort();
    const point = parseLatLon(text);
    if (point) {
      return show([{ name: `${point.lat}, ${point.lon}`, kind: "point", meta: "Latitude, longitude",
        bbox: [point.lon, point.lat, point.lon, point.lat], lon: point.lon, lat: point.lat }]);
    }
    if (text.length < 2) return close();
    const near = getNear();
    const params = new URLSearchParams({ q: text, lon: near.lon, lat: near.lat });
    request = new AbortController();
    try {
      const response = await fetch(`/places?${params}`, { signal: request.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const found = (await response.json()).results;
      if (input.value.trim() !== text) return;
      show(found, found.length ? "" : "No place of that name in your regions.");
    } catch (error) {
      if (error.name !== "AbortError") show([], `Search failed: ${error.message}`);
    }
  }

  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(search, 220); });
  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (list.hidden) { search(); return; }
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      if (results.length) active = (active + step + results.length) % results.length;
      highlight();
    } else if (event.key === "Enter") {
      event.preventDefault();
      clearTimeout(timer);
      if (!list.hidden && active >= 0) pick(active);
      else search();
    } else if (event.key === "Escape") {
      if (!list.hidden) { event.stopPropagation(); close(); } else input.blur();
    }
  });
  input.addEventListener("blur", () => close());
  input.addEventListener("focus", () => { if (input.value.trim() && results.length) show(results); });
}
