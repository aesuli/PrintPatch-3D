// 3D viewer: an approximate model built in the browser from the extract
// data (live with print settings), and the exact exported mesh.
//
// Model coordinates are printed millimetres: x east along the patch width,
// y north along its height (in the patch's rotated frame), z up from the
// model's underside.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const R = 6371000;
// Same colours as PART_COLORS in app/services/mesh.py.
export const PART_COLORS = {
  terrain: "#709a56", road: "#787878", sidewalk: "#aeaeae", bridge: "#5c5c5c",
  railway: "#574a42", water: "#3791cd", building: "#cc8f4c", wall: "#9e988c", structure: "#507e75",
  frame: "#d2cdbe", label: "#2f2f2f",
};

// The profile's part colour, else the default; land-cover materials are
// the profile's own (landcover.materials).
const colourOf = (profile, name) => {
  const material = profile.landcover && profile.landcover.materials[name];
  if (material) return material.color;
  return ((profile.output && profile.output.part_colors) || {})[name] || PART_COLORS[name] || "#999999";
};
const BASE_SIDE = "#8b8f7a";

// ── Patch frame ──────────────────────────────────────────────────────
function patchFrame(patch) {
  const lon0 = patch.center.lon, lat0 = patch.center.lat;
  const kx = Math.PI / 180 * R * Math.cos(lat0 * Math.PI / 180);
  const ky = Math.PI / 180 * R;
  const a = (patch.rotation_deg || 0) * Math.PI / 180;
  const cos = Math.cos(a), sin = Math.sin(a);
  return {
    w: patch.width_m, h: patch.height_m,
    // lon/lat → patch-local metres (u along width, v along height), centred.
    local(lon, lat) {
      const x = (lon - lon0) * kx, y = (lat - lat0) * ky;
      return [x * cos - y * sin, x * sin + y * cos];
    },
    lonlat(u, v) {
      const x = u * cos + v * sin, y = -u * sin + v * cos;
      return [lon0 + x / kx, lat0 + y / ky];
    },
    // Metres east/north of the patch centre → patch-local metres.
    rotate(x, y) { return [x * cos - y * sin, x * sin + y * cos]; },
    eastNorth(lon, lat) { return [(lon - lon0) * kx, (lat - lat0) * ky]; },
  };
}

// Bilinear sampler when the DEM is a full lon/lat grid (the normal case).
function gridSampler(points) {
  const lons = [...new Set(points.map((p) => p.lon))].sort((a, b) => a - b);
  const lats = [...new Set(points.map((p) => p.lat))].sort((a, b) => a - b);
  if (lons.length < 2 || lats.length < 2 || lons.length * lats.length !== points.length) return null;
  const li = new Map(lons.map((v, i) => [v, i])), lj = new Map(lats.map((v, j) => [v, j]));
  const grid = new Float64Array(points.length);
  points.forEach((p) => { grid[lj.get(p.lat) * lons.length + li.get(p.lon)] = p.e; });
  const find = (axis, value) => {
    let lo = 0, hi = axis.length - 2;
    if (value <= axis[0]) return [0, 0];
    if (value >= axis[axis.length - 1]) return [axis.length - 2, 1];
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (axis[mid] <= value) lo = mid; else hi = mid - 1; }
    return [lo, (value - axis[lo]) / (axis[lo + 1] - axis[lo])];
  };
  return (lon, lat) => {
    const [i, fx] = find(lons, lon), [j, fy] = find(lats, lat);
    const at = (a, b) => grid[b * lons.length + a];
    return (1 - fy) * ((1 - fx) * at(i, j) + fx * at(i + 1, j)) + fy * ((1 - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
  };
}

// Inverse-distance elevation sampler over a bucket grid (fallback).
function elevationSampler(points) {
  const cell = 25;
  const buckets = new Map();
  const key = (i, j) => `${i},${j}`;
  points.forEach((p) => {
    const k = key(Math.floor(p.u / cell), Math.floor(p.v / cell));
    if (!buckets.has(k)) buckets.set(k, []);
    buckets.get(k).push(p);
  });
  return (u, v) => {
    const i0 = Math.floor(u / cell), j0 = Math.floor(v / cell);
    for (let ring = 1; ring < 40; ring += 1) {
      let wsum = 0, zsum = 0, found = 0;
      for (let i = i0 - ring; i <= i0 + ring; i += 1) {
        for (let j = j0 - ring; j <= j0 + ring; j += 1) {
          const list = buckets.get(key(i, j));
          if (!list) continue;
          for (const p of list) {
            const d2 = (p.u - u) ** 2 + (p.v - v) ** 2;
            if (d2 < 1e-6) return p.e;
            const w = 1 / d2;
            wsum += w; zsum += w * p.e; found += 1;
          }
        }
      }
      if (found >= 3) return zsum / wsum;
    }
    return points.length ? points[0].e : 0;
  };
}

// ── Approximate model ────────────────────────────────────────────────
/**
 * Build the approximate model.
 * @param extract  /extract result (DEM already conditioned and exaggerated
 *                 with ``extract.effective_profile``)
 * @param profile  current working profile
 * @param mmPerM   current print scale
 */
// Patch outline in model mm (same rule as app/services/finishing.py).
function outlineMm(shape, W, H) {
  if (shape === "circle") {
    const r = Math.min(W, H) / 2;
    return [...Array(64).keys()].map((k) => [r * Math.cos(k * Math.PI / 32), r * Math.sin(k * Math.PI / 32)]);
  }
  if (shape === "hexagon") {
    const r = Math.min(W / 2, H / Math.sqrt(3));
    return [...Array(6).keys()].map((k) => [r * Math.cos(k * Math.PI / 3), r * Math.sin(k * Math.PI / 3)]);
  }
  return [[-W / 2, -H / 2], [W / 2, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]];
}

// Planes keeping the inside of a convex, counter-clockwise outline.
function clippingPlanes(outline) {
  return outline.map(([x0, y0], k) => {
    const [x1, y1] = outline[(k + 1) % outline.length];
    const normal = new THREE.Vector3(-(y1 - y0), x1 - x0, 0).normalize();
    return new THREE.Plane(normal, -(normal.x * x0 + normal.y * y0));
  });
}

// Side walls along an outline up to the surface, plus the bottom face.
function wallsAndBottom(outline, heightAt, step) {
  const positions = [];
  for (let k = 0; k < outline.length; k += 1) {
    const [x0, y0] = outline[k], [x1, y1] = outline[(k + 1) % outline.length];
    const n = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let s = 0; s < n; s += 1) {
      const ax = x0 + (x1 - x0) * s / n, ay = y0 + (y1 - y0) * s / n;
      const bx = x0 + (x1 - x0) * (s + 1) / n, by = y0 + (y1 - y0) * (s + 1) / n;
      const az = heightAt(ax, ay), bz = heightAt(bx, by);
      positions.push(ax, ay, 0, bx, by, 0, bx, by, bz, ax, ay, 0, bx, by, bz, ax, ay, az);
    }
  }
  const walls = new THREE.BufferGeometry();
  walls.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  walls.computeVertexNormals();
  const bottom = new THREE.ShapeGeometry(new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y))));
  bottom.scale(1, 1, -1);
  return [walls, bottom];
}

// Frame ring and label band, like the export (labels themselves not drawn).
// A rectangle gets its label band below; a circle or hexagon is offset all
// round by the frame plus the band, with the labels spread along it.
function frameShapes(outline, shape, profile, title) {
  const labels = profile.labels;
  const F = labels.frame_width_mm;
  const th = labels.text_height_mm;
  const hasTitle = Boolean(labels.title && title);
  const lines = (hasTitle ? 1 : 0) + (labels.coordinates ? 1 : 0);
  const marks = labels.scale_bar || labels.scale_ratio || labels.north_arrow;
  const anyLabel = lines > 0 || marks;
  if (F <= 0 && !anyLabel) return [];
  const pad = Math.max(2, th * 0.5);
  const xs = outline.map((p) => p[0]), ys = outline.map((p) => p[1]);
  let width = F;
  if (shape !== "rectangle" && anyLabel) {
    const heights = [hasTitle ? th : 0, labels.coordinates ? th * 0.6 : 0, marks ? th * 1.6 : 0];
    width += Math.max(...heights) + 2 * pad;
  }
  let outer = outline;
  if (width > 0) {
    const grow = shape === "hexagon" ? width / Math.cos(Math.PI / 6) : width;
    outer = shape === "rectangle"
      ? [[Math.min(...xs) - F, Math.min(...ys) - F], [Math.max(...xs) + F, Math.min(...ys) - F],
        [Math.max(...xs) + F, Math.max(...ys) + F], [Math.min(...xs) - F, Math.max(...ys) + F]]
      : outline.map(([x, y]) => { const r = Math.hypot(x, y); return [x * (r + grow) / r, y * (r + grow) / r]; });
  }
  if (shape === "rectangle" && anyLabel) {
    const textH = (lines ? th + (lines > 1 ? th * 0.6 + th * 0.5 : 0) : 0);
    const bandH = Math.max(textH, marks ? th * 1.6 : 0) + 2 * pad;
    const ox = outer.map((p) => p[0]), oy = outer.map((p) => p[1]);
    const minx = Math.min(...ox), maxx = Math.max(...ox), maxy = Math.max(...oy), miny = Math.min(...oy);
    outer = [[minx, miny - bandH], [maxx, miny - bandH], [maxx, maxy], [minx, maxy]];
  }
  const ring = new THREE.Shape(outer.map(([x, y]) => new THREE.Vector2(x, y)));
  ring.holes.push(new THREE.Path(outline.map(([x, y]) => new THREE.Vector2(x, y))));
  return [ring];
}

export function buildApproximate(extract, profile, mmPerM, { shape = "rectangle", title = "" } = {}) {
  const frame = patchFrame(extract.patch);
  const flat = profile.terrain.elevation_mode === "flat";
  const extracted = extract.effective_profile;
  const datum = profile.terrain.sea_level_offset_m;
  // Re-scale the extract's exaggeration to the current one.
  const ratio = profile.relief.vertical_exaggeration / (extracted.relief.vertical_exaggeration || 1);
  // Points added along rivers and breaklines are off the grid: the bilinear
  // sampler uses the grid alone.
  const pts = extract.dem_points.filter((p) => !p.added).map((p) => {
    const [u, v] = frame.local(p.lon, p.lat);
    return { u, v, lon: p.lon, lat: p.lat, e: flat ? 0 : datum + (p.elev - datum) * ratio };
  });
  const bilinear = gridSampler(pts);
  const sample = bilinear ? (u, v) => bilinear(...frame.lonlat(u, v)) : elevationSampler(pts);

  const long = Math.max(frame.w, frame.h);
  const cols = Math.max(8, Math.round(120 * frame.w / long));
  const rows = Math.max(8, Math.round(120 * frame.h / long));
  const heights = new Float32Array((cols + 1) * (rows + 1));
  let minE = Infinity;
  for (let j = 0; j <= rows; j += 1) {
    for (let i = 0; i <= cols; i += 1) {
      const e = sample(-frame.w / 2 + frame.w * i / cols, -frame.h / 2 + frame.h * j / rows);
      heights[j * (cols + 1) + i] = e;
      minE = Math.min(minE, e);
    }
  }
  const base = profile.base.thickness_mm;
  const zOf = (e) => (e - minE) * mmPerM + base;
  const group = new THREE.Group();

  // Terrain top with a painted feature texture, plus walls and bottom.
  const W = frame.w * mmPerM, H = frame.h * mmPerM;
  const top = new THREE.PlaneGeometry(W, H, cols, rows);
  const pos = top.attributes.position;
  for (let k = 0; k < pos.count; k += 1) {
    const i = k % (cols + 1), jFromTop = Math.floor(k / (cols + 1));
    const j = rows - jFromTop;  // PlaneGeometry rows run top (north) to bottom
    pos.setZ(k, zOf(heights[j * (cols + 1) + i]));
  }
  top.computeVertexNormals();
  const outline = outlineMm(shape, W, H);
  const planes = shape === "rectangle" ? [] : clippingPlanes(outline);
  const texture = paintFeatures(extract, profile, frame);
  group.add(new THREE.Mesh(top, new THREE.MeshStandardMaterial({ map: texture, roughness: 0.95, clippingPlanes: planes })));
  const heightAt = (x, y) => zOf(sample(x / mmPerM, y / mmPerM));
  const sideMaterial = new THREE.MeshStandardMaterial({ color: BASE_SIDE, roughness: 1, side: THREE.DoubleSide });
  wallsAndBottom(outline, heightAt, W / cols).forEach((g) => group.add(new THREE.Mesh(g, sideMaterial)));
  const frameMaterial = new THREE.MeshStandardMaterial({ color: PART_COLORS.frame, roughness: 0.9 });
  for (const s of frameShapes(outline, shape, profile, title)) {
    group.add(new THREE.Mesh(new THREE.ExtrudeGeometry(s, { depth: base, bevelEnabled: false }), frameMaterial));
  }

  // Buildings: the export's own geometry (pads, roofs, thickened parts).
  let modelTop = base + (Math.max(...heights) - minE) * mmPerM;
  const data = extract.buildings_mesh;
  if (profile.layers.buildings && data && data.complexes.length) {
    const terrainE = (e) => (flat ? 0 : datum + (e - datum) * ratio);
    const mesh = buildingMesh(data, frame, (z, padDatum) => zOf(terrainE(padDatum)) + (z - padDatum) * mmPerM, mmPerM, planes);
    group.add(mesh);
    modelTop = Math.max(modelTop, mesh.geometry.boundingBox.max.z);
  }
  return { group, size: [W, H, modelTop] };
}

function decode(base64, Type) {
  if (!base64) return new Type(0);
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  return new Type(bytes.buffer);
}

// An OSM colour value (CSS name or hex, with or without "#"), or null.
function osmColour(value) {
  if (!value) return null;
  let v = String(value).trim().toLowerCase().replace(/\s+/g, "");
  if (/^([0-9a-f]{3}|[0-9a-f]{6})$/.test(v)) v = `#${v}`;
  if (/^#([0-9a-f]{3}|[0-9a-f]{6})$/.test(v)) return new THREE.Color(v);
  if (THREE.Color.NAMES[v] !== undefined) return new THREE.Color(THREE.Color.NAMES[v]);
  return null;
}

/**
 * Building geometry from ``extract.buildings_mesh`` (see viewer_buildings):
 * each complex sits on its pad, which follows the live terrain exaggeration,
 * while its own heights stay true.
 */
function buildingMesh(data, frame, zAt, mmPerM, planes) {
  const vertices = decode(data.vertices, Float32Array);
  const faces = decode(data.faces, Uint32Array);
  const faceColours = decode(data.face_colours, Uint16Array);
  const fallback = new THREE.Color(PART_COLORS.building);
  const palette = data.palette.map((value) => osmColour(value) || fallback);
  const [ox, oy] = frame.eastNorth(...data.origin);
  const datumOf = new Float64Array(vertices.length / 3);
  for (const c of data.complexes) datumOf.fill(c.datum_m, c.vertex_start, c.vertex_start + c.vertex_count);
  const placed = new Float32Array(vertices.length);
  for (let k = 0; k < vertices.length / 3; k += 1) {
    const [u, v] = frame.rotate(ox + vertices[k * 3], oy + vertices[k * 3 + 1]);
    placed[k * 3] = u * mmPerM;
    placed[k * 3 + 1] = v * mmPerM;
    placed[k * 3 + 2] = zAt(vertices[k * 3 + 2], datumOf[k]);
  }
  // Flat-shaded with per-face colours: three vertices per face.
  const count = faces.length / 3;
  const pos = new Float32Array(count * 9), col = new Float32Array(count * 9);
  for (let f = 0; f < count; f += 1) {
    const colour = palette[faceColours[f]] || fallback;
    for (let k = 0; k < 3; k += 1) {
      const v = faces[f * 3 + k];
      pos.set(placed.subarray(v * 3, v * 3 + 3), f * 9 + k * 3);
      col.set([colour.r, colour.g, colour.b], f * 9 + k * 3);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.8, flatShading: true, clippingPlanes: planes,
  }));
}

const KIND_COLOR = {
  road: PART_COLORS.road, rail: PART_COLORS.railway, platform: PART_COLORS.sidewalk,
  water: PART_COLORS.water, wall: PART_COLORS.wall, structure: PART_COLORS.structure,
};
const WATER_SIDE = new Set(["pier", "breakwater", "jetty", "groyne", "dyke", "embankment"]);

function kindOf(p) {
  switch (p.scene_type) {
    case "TransportSurface": case "ActiveTravelSurface": case "ParkingSurface":
      return p.semantic_family === "railway" ? "rail" : "road";
    case "RailPlatform": return "platform";
    case "WaterBody": case "Watercourse": return "water";
    case "Barrier": return "wall";
    default: return p.semantic_family === "structure" && WATER_SIDE.has((p.tags || {}).man_made) ? "structure" : null;
  }
}

const LAYER_OF_KIND = { road: "roads", rail: "railways", platform: "railways", water: "water", wall: "walls", structure: "structures" };

// Paint roads, rail and water onto a canvas texture over the terrain top.
function paintFeatures(extract, profile, frame) {
  const long = Math.max(frame.w, frame.h);
  const px = 2048 / long;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(64, Math.round(frame.w * px));
  canvas.height = Math.max(64, Math.round(frame.h * px));
  const ctx = canvas.getContext("2d");
  // Land cover: the terrain takes its material; the other materials are
  // insets, painted under roads, rail and water.
  const landcover = profile.layers.terrain && profile.layers.landcover ? extract.landcover : null;
  const terrainMaterial = landcover && landcover.terrain_material !== "plain" ? landcover.terrain_material : "terrain";
  ctx.fillStyle = profile.layers.terrain ? colourOf(profile, terrainMaterial) : "#d8d8d8";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const toCanvas = ([lon, lat]) => {
    const [u, v] = frame.local(lon, lat);
    return [(u + frame.w / 2) * px, (frame.h / 2 - v) * px];
  };
  for (const f of landcover ? landcover.regions.features : []) {
    if (f.properties.material === landcover.terrain_material) continue;
    ctx.fillStyle = colourOf(profile, f.properties.material);
    const g = f.geometry;
    const polygons = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
    for (const polygon of polygons) {
      ctx.beginPath();
      polygon.forEach((ring) => ring.forEach((c, i) => { const [x, y] = toCanvas(c); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }));
      ctx.fill("evenodd");
    }
  }
  const order = ["water", "structure", "road", "platform", "rail", "wall"];
  const features = extract.osm_features.features.filter((f) => {
    const p = f.properties || {};
    if (p.inclusion && p.inclusion.status === "omitted") return false;
    const kind = kindOf(p);
    if (!kind || !profile.layers[LAYER_OF_KIND[kind]]) return false;
    if (kind === "water" && p.scene_type === "WaterBody" && !profile.layers.lakes && !profile.layers.sea) return false;
    return true;
  }).sort((a, b) => order.indexOf(kindOf(a.properties)) - order.indexOf(kindOf(b.properties)));
  ctx.lineCap = "butt";
  ctx.lineJoin = "round";
  for (const f of features) {
    const p = f.properties;
    const kind = kindOf(p);
    ctx.fillStyle = ctx.strokeStyle = KIND_COLOR[kind];
    const g = f.geometry;
    const polygons = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
    const lines = g.type === "LineString" ? [g.coordinates] : g.type === "MultiLineString" ? g.coordinates : [];
    for (const polygon of polygons) {
      ctx.beginPath();
      polygon.forEach((ring) => ring.forEach((c, i) => { const [x, y] = toCanvas(c); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }));
      ctx.fill("evenodd");
    }
    const width = (p.resolved_measurements || []).find((m) => m.unit === "m" && m.name.endsWith("width"));
    ctx.lineWidth = Math.max(1, (width ? width.value : kind === "water" ? 6 : 4) * px);
    for (const line of lines) {
      ctx.beginPath();
      line.forEach((c, i) => { const [x, y] = toCanvas(c); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

// ── Exact mesh ───────────────────────────────────────────────────────
export function parseMeshBin(buffer) {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== "PPM1") throw new Error("unexpected mesh data");
  const [nv, nf] = new Uint32Array(buffer, 4, 2);
  const vertices = new Float32Array(buffer, 12, nv * 3);
  const faces = new Uint32Array(buffer, 12 + nv * 12, nf * 3);
  const colors = new Uint8Array(buffer, 12 + nv * 12 + nf * 12, nf * 3);
  // Flat-shaded, per-face colours: expand to three vertices per face.
  const pos = new Float32Array(nf * 9);
  const col = new Float32Array(nf * 9);
  for (let f = 0; f < nf; f += 1) {
    for (let k = 0; k < 3; k += 1) {
      const v = faces[f * 3 + k];
      pos.set(vertices.subarray(v * 3, v * 3 + 3), f * 9 + k * 3);
      col[f * 9 + k * 3] = (colors[f * 3] / 255) ** 2.2;
      col[f * 9 + k * 3 + 1] = (colors[f * 3 + 1] / 255) ** 2.2;
      col[f * 9 + k * 3 + 2] = (colors[f * 3 + 2] / 255) ** 2.2;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  const box = geometry.boundingBox;
  // Centre in x/y, underside at z = 0, like the approximate model.
  geometry.translate(-(box.min.x + box.max.x) / 2, -(box.min.y + box.max.y) / 2, -box.min.z);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, flatShading: true }));
  const group = new THREE.Group();
  group.add(mesh);
  return { group, size: [box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z], triangles: nf };
}

// ── Viewer ───────────────────────────────────────────────────────────
export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  scene.add(sun);
  let current = null;
  let lastSize = null;
  let running = false;

  function resize() {
    const { clientWidth: w, clientHeight: h } = container;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);

  function frameModel(size, keepView) {
    const [w, h, z] = size;
    const radius = Math.hypot(w, h, z) / 2;
    controls.target.set(0, 0, z / 3);
    sun.position.set(-w, -h * 1.5, radius * 3);
    if (!keepView) {
      const d = radius / Math.sin(camera.fov * Math.PI / 360) * 1.05;
      camera.position.set(0, -d * 0.8, d * 0.62);
    }
    camera.near = radius / 100;
    camera.far = radius * 100;
    camera.updateProjectionMatrix();
    controls.update();
  }

  function loop() {
    if (!running) return;
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(loop);
  }

  function dispose(object) {
    object.traverse((node) => {
      if (node.geometry) node.geometry.dispose();
      if (node.material) {
        if (node.material.map) node.material.map.dispose();
        node.material.dispose();
      }
    });
  }

  return {
    /** Replace the shown model; keeps the camera when the size is similar. */
    show(model) {
      if (current) { scene.remove(current); dispose(current); }
      current = model.group;
      scene.add(current);
      const similar = lastSize && model.size.every((v, i) => Math.abs(v - lastSize[i]) < 0.25 * Math.max(...lastSize));
      frameModel(model.size, similar);
      lastSize = model.size;
    },
    clear() { if (current) { scene.remove(current); dispose(current); current = null; } lastSize = null; },
    resetView() { if (lastSize) frameModel(lastSize, false); },
    setActive(flag) {
      if (flag === running) return;
      running = flag;
      if (flag) { resize(); loop(); }
    },
  };
}
