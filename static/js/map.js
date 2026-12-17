// MapLibre map: base map, patch selection tools and the 2D preview layers.
//
// A selection is {west, south, east, north, rotation_deg}: an axis-aligned
// box around the patch centre, rotated clockwise by rotation_deg.

import { currentTheme, onThemeChange } from "./ui.js";

const R = 6371000;
const HANDLE_PX = 10;
const CORNERS = ["nw", "ne", "se", "sw"];
const VIEW_KEY = "pp_last_view";

// ── Geometry helpers ─────────────────────────────────────────────────
export function metersSize(b) {
  const lat0 = (b.south + b.north) / 2;
  const h = (b.north - b.south) * Math.PI / 180 * R;
  const w = (b.east - b.west) * Math.PI / 180 * R * Math.cos(lat0 * Math.PI / 180);
  const diag = Math.hypot(w, h);
  return { w, h, diag };
}

export function selectionToPatch(b) {
  const size = metersSize(b);
  return {
    center: { lon: (b.west + b.east) / 2, lat: (b.south + b.north) / 2 },
    width_m: size.w, height_m: size.h, rotation_deg: ((b.rotation_deg || 0) % 360 + 360) % 360,
    shape: b.shape || "rectangle",
  };
}

export function patchToSelection(patch) {
  const lat = patch.center.lat;
  const dLat = (patch.height_m / 2) / R * 180 / Math.PI;
  const dLon = (patch.width_m / 2) / (R * Math.cos(lat * Math.PI / 180)) * 180 / Math.PI;
  return { west: patch.center.lon - dLon, south: lat - dLat,
    east: patch.center.lon + dLon, north: lat + dLat, rotation_deg: patch.rotation_deg || 0,
    shape: patch.shape || "rectangle" };
}

function centre(b) { return { lng: (b.west + b.east) / 2, lat: (b.south + b.north) / 2 }; }

// Rotate a local offset (degrees of lon scaled by cos(lat), degrees of lat).
function rotateLocal(x, y, angleDeg) {
  const a = angleDeg * Math.PI / 180;
  return [x * Math.cos(a) + y * Math.sin(a), -x * Math.sin(a) + y * Math.cos(a)];
}

function rotatedRing(b) {
  const c = centre(b);
  const cosLat = Math.cos(c.lat * Math.PI / 180);
  return [[b.west, b.south], [b.east, b.south], [b.east, b.north], [b.west, b.north], [b.west, b.south]]
    .map(([lon, lat]) => {
      const [x, y] = rotateLocal((lon - c.lng) * cosLat, lat - c.lat, b.rotation_deg || 0);
      return [c.lng + x / cosLat, c.lat + y];
    });
}

// The patch outline: the box, or the largest centred circle / flat-topped
// hexagon inside it (same rule as app/services/finishing.py).
function shapeRing(b) {
  if (!b.shape || b.shape === "rectangle") return rotatedRing(b);
  const c = centre(b);
  const cosLat = Math.cos(c.lat * Math.PI / 180);
  const hx = (b.east - b.west) / 2 * cosLat, hy = (b.north - b.south) / 2;
  const points = [];
  if (b.shape === "circle") {
    const r = Math.min(hx, hy);
    for (let k = 0; k <= 64; k += 1) points.push([r * Math.cos(k * Math.PI / 32), r * Math.sin(k * Math.PI / 32)]);
  } else {
    const r = Math.min(hx, 2 * hy / Math.sqrt(3));
    for (let k = 0; k <= 6; k += 1) points.push([r * Math.cos(k * Math.PI / 3), r * Math.sin(k * Math.PI / 3)]);
  }
  return points.map(([x, y]) => {
    const [rx, ry] = rotateLocal(x, y, b.rotation_deg || 0);
    return [c.lng + rx / cosLat, c.lat + ry];
  });
}

function cornerLngLat(b, corner) {
  const ring = rotatedRing(b);
  const index = { sw: 0, se: 1, ne: 2, nw: 3 }[corner];
  return { lng: ring[index][0], lat: ring[index][1] };
}

function rotateHandleLngLat(b) {
  const c = centre(b);
  const cosLat = Math.cos(c.lat * Math.PI / 180);
  const half = (b.north - b.south) / 2;
  const [x, y] = rotateLocal(0, half * 1.18, b.rotation_deg || 0);
  const top = rotateLocal(0, half, b.rotation_deg || 0);
  return {
    handle: { lng: c.lng + x / cosLat, lat: c.lat + y },
    edge: { lng: c.lng + top[0] / cosLat, lat: c.lat + top[1] },
  };
}

function fromCorners(fixed, moving, rotationDeg) {
  const c = { lng: (fixed.lng + moving.lng) / 2, lat: (fixed.lat + moving.lat) / 2 };
  const cosLat = Math.cos(c.lat * Math.PI / 180);
  const [x, y] = rotateLocal((moving.lng - fixed.lng) * cosLat, moving.lat - fixed.lat, -rotationDeg);
  const halfLon = Math.abs(x) / (2 * cosLat), halfLat = Math.abs(y) / 2;
  return { west: c.lng - halfLon, south: c.lat - halfLat, east: c.lng + halfLon,
    north: c.lat + halfLat, rotation_deg: rotationDeg };
}

function boxFrom(a, b) {
  return { west: Math.min(a.lng, b.lng), east: Math.max(a.lng, b.lng),
    south: Math.min(a.lat, b.lat), north: Math.max(a.lat, b.lat), rotation_deg: 0 };
}

const fc = (features) => ({ type: "FeatureCollection", features });

// ── Base map styling ─────────────────────────────────────────────────
// The raster base map, shared with the Regions page's map.
export function baseStyle() {
  return {
    version: 8,
    sources: { osm: { type: "raster", tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], tileSize: 256, maxzoom: 19 } },
    layers: [{ id: "osm-tiles", type: "raster", source: "osm", paint: rasterPaint(currentTheme()) }],
  };
}

export function rasterPaint(theme) {
  return theme === "dark"
    ? { "raster-brightness-min": 0.82, "raster-brightness-max": 0.1, "raster-hue-rotate": 180,
      "raster-saturation": -0.35, "raster-contrast": 0.05 }
    : { "raster-brightness-min": 0, "raster-brightness-max": 1, "raster-hue-rotate": 0,
      "raster-saturation": 0, "raster-contrast": 0 };
}

export function applyTheme(map, theme) {
  if (!map.getLayer("osm-tiles")) return;
  for (const [key, value] of Object.entries(rasterPaint(theme))) map.setPaintProperty("osm-tiles", key, value);
}

function savedView() {
  try {
    const raw = localStorage.getItem(VIEW_KEY);
    const v = raw && JSON.parse(raw);
    return v && Array.isArray(v.center) && Number.isFinite(v.zoom) ? v : null;
  } catch (_) { return null; }
}

export function zoomForBBox(b) {
  const z = Math.min(Math.log2(360 / Math.max(b.east - b.west, 1e-6)), Math.log2(180 / Math.max(b.north - b.south, 1e-6)));
  return Math.min(Math.max(z - 0.6, 2), 12);
}

export function boundsOf(collection) {
  let west = 180, south = 90, east = -180, north = -90;
  const visit = (c) => {
    if (typeof c[0] === "number") {
      west = Math.min(west, c[0]); east = Math.max(east, c[0]);
      south = Math.min(south, c[1]); north = Math.max(north, c[1]);
    } else c.forEach(visit);
  };
  (collection.features || [collection]).forEach((f) => visit((f.geometry || f).coordinates));
  return { west, south, east, north };
}

// ── Preview layers ───────────────────────────────────────────────────
const PREVIEW_COLORS = {
  water: "#4a90d9", coast: "#2f6fb0", road: "#7b8190", rail: "#3b3b45",
  platform: "#9a9aa5", wall: "#8b5e3c", structure: "#b09878",
};
const PREVIEW_FALLBACK_WIDTH_M = { road: 5, rail: 3, platform: 3, water: 6, wall: 1, structure: 3 };
const WATER_SIDE = new Set(["pier", "breakwater", "jetty", "groyne", "dyke", "embankment"]);

function previewKind(p) {
  const tags = p.tags || {};
  switch (p.scene_type) {
    case "TransportSurface": case "ActiveTravelSurface": case "ParkingSurface":
      return p.semantic_family === "railway" ? "rail" : "road";
    case "RailPlatform": return "platform";
    case "WaterBody": case "Watercourse": return "water";
    case "Coastline": return "coast";
    case "Barrier": return "wall";
    default: return p.semantic_family === "structure" && WATER_SIDE.has(tags.man_made) ? "structure" : null;
  }
}

function previewWidthM(p, kind) {
  const m = (p.resolved_measurements || []).find((item) => item.unit === "m" && item.name.endsWith("width"));
  return m ? m.value : PREVIEW_FALLBACK_WIDTH_M[kind] || 1;
}

// ── The map controller ───────────────────────────────────────────────
export function createMap({ container, onSelection, onToolChange, onReady }) {
  const gl = window.maplibregl;
  const view = savedView();
  const map = new gl.Map({
    container,
    style: baseStyle(),
    center: view ? view.center : [-0.1275, 51.5008],
    zoom: view ? view.zoom : 15,
    attributionControl: false,
  });
  map.addControl(new gl.NavigationControl({ showCompass: false }), "top-right");
  map.boxZoom.disable();
  onThemeChange((theme) => applyTheme(map, theme));

  let saveTimer = null;
  map.on("moveend", () => {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      const c = map.getCenter();
      try { localStorage.setItem(VIEW_KEY, JSON.stringify({ center: [c.lng, c.lat], zoom: map.getZoom() })); } catch (_) {}
    }, 300);
  });
  let coverage = fc([]);
  let centredOnCoverage = Boolean(view);

  let selection = null;
  let tool = "navigate";
  let locked = false;
  let shiftDown = false;
  const drag = { mode: "idle" };

  function draw(b) {
    if (!map.getSource("selection")) return;
    map.getSource("selection").setData(fc(b ? [
      { type: "Feature", properties: { kind: "shape" }, geometry: { type: "Polygon", coordinates: [shapeRing(b)] } },
      ...(b.shape && b.shape !== "rectangle"
        ? [{ type: "Feature", properties: { kind: "box" }, geometry: { type: "LineString", coordinates: rotatedRing(b) } }] : []),
    ] : []));
    const handles = [];
    if (b && !locked) {
      CORNERS.forEach((corner) => {
        const ll = cornerLngLat(b, corner);
        handles.push({ type: "Feature", properties: { kind: "corner" }, geometry: { type: "Point", coordinates: [ll.lng, ll.lat] } });
      });
      const { handle, edge } = rotateHandleLngLat(b);
      handles.push({ type: "Feature", properties: { kind: "rotate" }, geometry: { type: "Point", coordinates: [handle.lng, handle.lat] } });
      handles.push({ type: "Feature", properties: { kind: "stem" }, geometry: { type: "LineString", coordinates: [[edge.lng, edge.lat], [handle.lng, handle.lat]] } });
    }
    map.getSource("selection-handles").setData(fc(handles));
  }

  function hit(point) {
    if (!selection || locked) return null;
    const near = (ll) => {
      const p = map.project([ll.lng, ll.lat]);
      return Math.hypot(p.x - point.x, p.y - point.y) <= HANDLE_PX;
    };
    const rotate = rotateHandleLngLat(selection).handle;
    if (near(rotate)) return { kind: "rotate" };
    const corner = CORNERS.find((c) => near(cornerLngLat(selection, c)));
    if (corner) return { kind: "corner", corner };
    const inside = map.queryRenderedFeatures([point.x, point.y], { layers: ["selection-fill"] }).length > 0;
    return inside ? { kind: "inside" } : null;
  }

  function cursorFor(point) {
    if (drag.mode !== "idle") return;
    const h = point && hit(point);
    const drawing = !locked && (tool === "draw" || shiftDown);
    map.getCanvas().style.cursor = h && h.kind === "rotate" ? "grab"
      : h && h.kind === "corner" ? "nwse-resize"
      : drawing ? "crosshair" : h ? "move" : "";
  }

  function setTool(next) {
    tool = next;
    cursorFor(null);
    onToolChange && onToolChange(tool);
  }

  function bearingFromCentre(ll) {
    const c = centre(selection);
    const cosLat = Math.cos(c.lat * Math.PI / 180);
    const deg = Math.atan2((ll.lng - c.lng) * cosLat, ll.lat - c.lat) * 180 / Math.PI;
    return Math.round(((deg % 360) + 360) % 360 * 10) / 10;
  }

  map.on("load", () => {
    // The downloaded regions: outside them a patch has no map data.
    map.addSource("coverage", { type: "geojson", data: coverage });
    map.addLayer({ id: "coverage-line", type: "line", source: "coverage", paint: {
      "line-color": ["case", ["get", "osm"], "#1d7f4b", "#8a94a6"], "line-width": 1.5,
      "line-dasharray": [4, 3], "line-opacity": 0.8 } });
    map.addSource("selection", { type: "geojson", data: fc([]) });
    map.addLayer({ id: "selection-fill", type: "fill", source: "selection", filter: ["==", ["get", "kind"], "shape"], paint: { "fill-color": "#ff8c00", "fill-opacity": 0.12 } });
    map.addLayer({ id: "selection-line", type: "line", source: "selection", filter: ["==", ["get", "kind"], "shape"], paint: { "line-color": "#ff8c00", "line-width": 2 } });
    map.addLayer({ id: "selection-box", type: "line", source: "selection", filter: ["==", ["get", "kind"], "box"], paint: { "line-color": "#ff8c00", "line-width": 1, "line-dasharray": [3, 3], "line-opacity": 0.7 } });
    map.addSource("selection-handles", { type: "geojson", data: fc([]) });
    map.addLayer({ id: "selection-stem", type: "line", source: "selection-handles", filter: ["==", ["get", "kind"], "stem"], paint: { "line-color": "#ff8c00", "line-width": 2 } });
    map.addLayer({
      id: "selection-handles", type: "circle", source: "selection-handles", filter: ["!=", ["get", "kind"], "stem"],
      paint: {
        "circle-radius": 6, "circle-stroke-width": 2, "circle-stroke-color": "#ff8c00",
        "circle-color": ["match", ["get", "kind"], "rotate", "#ffffff", "#ff8c00"],
      },
    });
    // A patch set before the map loaded (typed or restored early) shows now.
    draw(selection);

    map.on("mousedown", (ev) => {
      if (locked) return;
      const h = hit(ev.point);
      if (h && h.kind === "corner") {
        const opposite = { nw: "se", ne: "sw", se: "nw", sw: "ne" }[h.corner];
        Object.assign(drag, { mode: "resize", fixed: cornerLngLat(selection, opposite), rotation: selection.rotation_deg || 0 });
      } else if (h && h.kind === "rotate") {
        Object.assign(drag, { mode: "rotate" });
        map.getCanvas().style.cursor = "grabbing";
      } else if (tool === "draw" || ev.originalEvent.shiftKey) {
        Object.assign(drag, { mode: "draw", start: ev.lngLat, shape: (selection && selection.shape) || "rectangle" });
      } else if (h && h.kind === "inside") {
        Object.assign(drag, { mode: "move", start: ev.lngLat, patch: selectionToPatch(selection) });
      } else return;
      map.dragPan.disable();
      ev.preventDefault();
    });

    const current = (ev) => {
      if (drag.mode === "resize") return { ...fromCorners(drag.fixed, ev.lngLat, drag.rotation), shape: selection.shape };
      if (drag.mode === "rotate") return { ...selection, rotation_deg: bearingFromCentre(ev.lngLat) };
      if (drag.mode === "draw") return { ...boxFrom(drag.start, ev.lngLat), shape: drag.shape };
      if (drag.mode === "move") {
        // Move the centre and keep the size in metres, not in degrees.
        const c = drag.patch.center;
        return patchToSelection({ ...drag.patch, center: {
          lon: c.lon + ev.lngLat.lng - drag.start.lng, lat: c.lat + ev.lngLat.lat - drag.start.lat } });
      }
      return null;
    };

    map.on("mousemove", (ev) => {
      if (drag.mode === "idle") return cursorFor(ev.point);
      draw(current(ev));
    });

    map.on("mouseup", (ev) => {
      if (drag.mode === "idle") return;
      const result = current(ev);
      const mode = drag.mode;
      drag.mode = "idle";
      map.dragPan.enable();
      const p1 = mode === "draw" || mode === "move" ? map.project(drag.start) : null;
      const tooSmall = p1 !== null && Math.hypot(p1.x - ev.point.x, p1.y - ev.point.y) < (mode === "draw" ? 6 : 3);
      if (result && !tooSmall) {
        selection = result;
        draw(selection);
        onSelection(selection, mode);
        if (mode === "draw" && tool === "draw") setTool("navigate");
      } else draw(selection);
      cursorFor(ev.point);
    });
    onReady && onReady();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Shift") { shiftDown = true; cursorFor(null); }
    const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement && document.activeElement.tagName);
    if (typing || ev.ctrlKey || ev.metaKey || ev.altKey || document.querySelector("dialog[open]")) return;
    if (ev.key === "Escape" && drag.mode !== "idle") {
      drag.mode = "idle";
      map.dragPan.enable();
      draw(selection);
      setTool("navigate");
    } else if (ev.key === "Escape" && tool === "draw") setTool("navigate");
    else if (ev.key === "h" || ev.key === "H") setTool("navigate");
    else if ((ev.key === "r" || ev.key === "R") && !locked) setTool("draw");
  });
  document.addEventListener("keyup", (ev) => {
    if (ev.key === "Shift") { shiftDown = false; cursorFor(null); }
  });

  // ── Preview layers ─────────────────────────────────────────────────
  function addPreviewLayers(latitude) {
    if (map.getSource("pp-preview")) return;
    map.addSource("pp-terrain", { type: "geojson", data: fc([]) });
    map.addLayer({ id: "pp-terrain", type: "fill", source: "pp-terrain",
      paint: { "fill-color": "rgba(150, 160, 100, 0.18)" } }, "selection-fill");
    map.addSource("pp-landcover", { type: "geojson", data: fc([]) });
    map.addLayer({ id: "pp-landcover", type: "fill", source: "pp-landcover",
      paint: { "fill-color": ["get", "colour"], "fill-opacity": 0.6 } }, "selection-fill");
    map.addSource("pp-preview", { type: "geojson", data: fc([]) });
    const mppZ0 = 156543.03392 * Math.cos(latitude * Math.PI / 180);
    const lineWidth = ["interpolate", ["exponential", 2], ["zoom"],
      0, ["/", ["get", "w"], mppZ0], 24, ["/", ["*", ["get", "w"], 16777216], mppZ0]];
    const color = ["match", ["get", "kind"], ...Object.entries(PREVIEW_COLORS).flat(), "#999999"];
    map.addLayer({ id: "pp-fill", type: "fill", source: "pp-preview", filter: ["==", ["geometry-type"], "Polygon"],
      paint: { "fill-color": color, "fill-opacity": 0.78 } }, "selection-fill");
    map.addLayer({ id: "pp-line", type: "line", source: "pp-preview",
      filter: ["all", ["==", ["geometry-type"], "LineString"], ["!=", ["get", "kind"], "coast"]],
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: { "line-color": color, "line-width": lineWidth, "line-opacity": 0.85 } }, "selection-fill");
    map.addLayer({ id: "pp-coast", type: "line", source: "pp-preview", filter: ["==", ["get", "kind"], "coast"],
      paint: { "line-color": PREVIEW_COLORS.coast, "line-width": 2 } }, "selection-fill");
    map.addSource("pp-buildings", { type: "geojson", data: fc([]) });
    map.addLayer({ id: "pp-buildings", type: "fill-extrusion", source: "pp-buildings", paint: {
      "fill-extrusion-color": ["interpolate", ["linear"], ["get", "h"], 0, "#e07b39", 60, "#b03a2e"],
      "fill-extrusion-height": ["get", "h"], "fill-extrusion-base": ["get", "base"], "fill-extrusion-opacity": 0.82,
    } }, "selection-fill");
  }

  function renderPreview(data) {
    const b = data.bbox;
    addPreviewLayers((b.south + b.north) / 2);
    const included = data.osm_features.features.filter((f) => !(f.properties.inclusion && f.properties.inclusion.status === "omitted"));
    const buildings = included.filter((f) => f.properties.tags && (f.properties.tags.building || f.properties.tags["building:part"]))
      .map((f) => {
        const h = Number.isFinite(f.properties.height_estimated) ? f.properties.height_estimated : 5;
        const base = Number.isFinite(f.properties.min_height_estimated) ? f.properties.min_height_estimated : 0;
        return { ...f, properties: { h, base: Math.min(base, h) } };
      });
    map.getSource("pp-buildings").setData(fc(buildings));
    const flat = [];
    included.forEach((f) => {
      const kind = previewKind(f.properties);
      const type = f.geometry && f.geometry.type;
      if (!kind || !["Polygon", "LineString", "MultiPolygon", "MultiLineString"].includes(type)) return;
      const parts = type.startsWith("Multi")
        ? f.geometry.coordinates.map((coordinates) => ({ type: type.slice(5), coordinates })) : [f.geometry];
      parts.forEach((geometry) => flat.push({ type: "Feature", geometry, properties: { kind, w: previewWidthM(f.properties, kind) } }));
    });
    map.getSource("pp-preview").setData(fc(flat));
    const terrainOn = !data.decision_summary || data.decision_summary.terrain.enabled;
    // Land cover: inset materials in their part colours; the terrain tint
    // takes the terrain's own material.
    const landcover = terrainOn ? data.landcover : null;
    const materials = (data.effective_profile && data.effective_profile.landcover.materials) || {};
    const colours = Object.fromEntries(Object.entries(materials).map(([name, m]) => [name, m.color]));
    map.getSource("pp-landcover").setData(fc(landcover ? landcover.regions.features
      .filter((f) => f.properties.material !== landcover.terrain_material)
      .map((f) => ({ ...f, properties: { colour: colours[f.properties.material] || "#999999" } })) : []));
    map.setPaintProperty("pp-terrain", "fill-color",
      landcover && landcover.terrain_material !== "plain" && colours[landcover.terrain_material]
        ? colours[landcover.terrain_material] : "rgba(150, 160, 100, 0.18)");
    map.setPaintProperty("pp-terrain", "fill-opacity", landcover && landcover.terrain_material !== "plain" ? 0.35 : 1);
    map.getSource("pp-terrain").setData(fc(terrainOn && selection ? [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [shapeRing(selection)] } }] : []));
  }

  function clearPreview() {
    for (const id of ["pp-buildings", "pp-coast", "pp-line", "pp-fill", "pp-landcover", "pp-terrain"]) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of ["pp-buildings", "pp-preview", "pp-landcover", "pp-terrain"]) if (map.getSource(id)) map.removeSource(id);
  }

  return {
    map,
    get selection() { return selection; },
    get tool() { return tool; },
    setTool,
    setSelection(b, { fit = false } = {}) {
      selection = b;
      draw(b);
      if (b && fit) {
        const ring = rotatedRing(b);
        const lons = ring.map((p) => p[0]), lats = ring.map((p) => p[1]);
        map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], { padding: 80, duration: 500 });
      }
    },
    setLocked(flag) { locked = flag; draw(selection); cursorFor(null); },
    renderPreview,
    clearPreview,
    setCoverage(data) {
      coverage = data || fc([]);
      if (map.getSource("coverage")) map.getSource("coverage").setData(coverage);
      if (!centredOnCoverage && coverage.features.length) {
        centredOnCoverage = true;
        const b = boundsOf(coverage);
        map.jumpTo({ center: [(b.west + b.east) / 2, (b.south + b.north) / 2], zoom: zoomForBBox(b) });
      }
    },
    flyToBounds(b) { map.flyTo({ center: [(b.west + b.east) / 2, (b.south + b.north) / 2], zoom: zoomForBBox(b) }); },
  };
}
