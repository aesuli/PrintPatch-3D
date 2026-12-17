"""Print finishing on a built model, in printed millimetres.

Runs after :func:`app.services.mesh.build_full_mesh`, whose output is centred
on (0, 0) with x along the patch width.  In order:

1. clip to the patch shape (rectangle, circle, hexagon) and edge style;
2. hollow the terrain base, with vent channels for resin;
3. add the frame and embossed labels;
4. split into bed-sized tiles with the chosen joints.

Booleans run per coloured part so part colours survive.  In single-solid
mode the whole model is one part.  Nothing runs unless a setting asks for it,
so the default export is unchanged.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.affinity import rotate as rotate2d
from shapely.affinity import translate as translate2d
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import progress, strokefont
from .parts import PART_COLORS, split_mesh
from .solids import unpinch
from .geometry_errors import FALLBACK, record

logger = logging.getLogger("printpatch.finishing")

_COLOR_TO_PART = {tuple(rgba[:3]): name for name, rgba in PART_COLORS.items()}
_EPS = 1e-3


@dataclass
class Finished:
    tiles: list[tuple[str, trimesh.Trimesh]]
    assembled: trimesh.Trimesh
    extras: dict[str, trimesh.Trimesh] = field(default_factory=dict)
    readme: str | None = None
    report: dict = field(default_factory=dict)


# ── Geometry helpers ─────────────────────────────────────────────────
def outline_polygon(shape: str, width_mm: float, height_mm: float) -> Polygon:
    if shape == "circle":
        return Point(0, 0).buffer(min(width_mm, height_mm) / 2, quad_segs=24)
    if shape == "hexagon":
        r = min(width_mm / 2, height_mm / math.sqrt(3))
        return Polygon([(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
                        for a in range(0, 360, 60)])
    return box(-width_mm / 2, -height_mm / 2, width_mm / 2, height_mm / 2)


def _prism(polygon, z0: float, z1: float) -> trimesh.Trimesh:
    polys = [part for part in getattr(polygon, "geoms", [polygon]) if part.geom_type == "Polygon"]
    meshes = []
    for poly in polys:
        if poly.is_empty or poly.area < 1e-6:
            continue
        m = trimesh.creation.extrude_polygon(poly, z1 - z0)
        m.apply_translation([0, 0, z0])
        meshes.append(m)
    if not meshes:
        return trimesh.Trimesh()
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


def _boolean(op: str, meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    fn = {"and": trimesh.boolean.intersection, "or": trimesh.boolean.union,
          "minus": trimesh.boolean.difference}[op]
    return fn(meshes, engine="manifold")


def _bounds_overlap(a, b) -> bool:
    return bool(np.all(a[0] <= b[1]) and np.all(b[0] <= a[1]))


def _paint(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    if len(mesh.faces):
        mesh.visual.face_colors = np.tile(np.asarray(PART_COLORS[name], np.uint8), (len(mesh.faces), 1))
    return mesh


def split_parts(mesh: trimesh.Trimesh) -> dict[str, trimesh.Trimesh]:
    """Group faces by part colour (unknown colours count as terrain)."""
    colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)[:, :3]
    names = np.array([_COLOR_TO_PART.get(tuple(c), "terrain") for c in colors.tolist()])
    parts = {}
    for name in PART_COLORS:
        index = np.flatnonzero(names == name)
        if len(index):
            parts[name] = _paint(mesh.submesh([index], append=True, repair=False), name)
    return parts


def _clip(part: trimesh.Trimesh, region: trimesh.Trimesh, name: str, report: dict,
          op: str = "and") -> trimesh.Trimesh:
    """``part ∩ region`` (or ``part − region``), robust to parts that are a
    union of touching bodies: on failure, retry per connected component."""
    if part.is_empty:
        return part
    if not _bounds_overlap(part.bounds, region.bounds):
        return trimesh.Trimesh() if op == "and" else part
    part, split = unpinch(part)
    if split:
        report["unpinched_edges"] = report.get("unpinched_edges", 0) + split
    try:
        return _paint(_boolean(op, [part, region]), name)
    except Exception as exc:  # noqa: BLE001 - manifold rejects non-manifold unions
        record("finishing", exc, outcome=FALLBACK)
        pieces = []
        for body in split_mesh(part):
            try:
                pieces.append(_boolean(op, [body, region]))
            except Exception as exc:  # noqa: BLE001
                inside = np.all(body.bounds[0] >= region.bounds[0]) and np.all(body.bounds[1] <= region.bounds[1])
                if op == "minus" or inside:
                    pieces.append(body)
                else:
                    record("finishing", exc)
                    report.setdefault("dropped_bodies", {}).setdefault(name, 0)
                    report["dropped_bodies"][name] += 1
        pieces = [p for p in pieces if not p.is_empty]
        if not pieces:
            return trimesh.Trimesh()
        return _paint(trimesh.util.concatenate(pieces), name)


def _drop_scraps(mesh: trimesh.Trimesh, report: dict) -> trimesh.Trimesh:
    """Remove the near-empty pieces a clip leaves where a part's face lies
    on the cut (thinner than 1 µm or under 0.0001 mm³)."""
    if mesh.is_empty:
        return mesh
    pieces = split_mesh(mesh)
    keep = [piece for piece in pieces
            if (piece.bounds[1] - piece.bounds[0]).min() > 1e-3 and abs(piece.volume) > 1e-4]
    if len(keep) == len(pieces):
        return mesh
    report["seam_scraps_dropped"] = report.get("seam_scraps_dropped", 0) + len(pieces) - len(keep)
    if not keep:
        return trimesh.Trimesh()
    result = trimesh.util.concatenate(keep)
    result.visual.face_colors = mesh.visual.face_colors[0]
    return result


def _concat(parts: dict[str, trimesh.Trimesh]) -> trimesh.Trimesh:
    meshes = [m for m in parts.values() if not m.is_empty]
    return trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()


# ── 1. Shape and edge ────────────────────────────────────────────────
def _shape_region(outline: Polygon, z0: float, z1: float, edge: str, chamfer: float) -> trimesh.Trimesh:
    if edge != "bottom_chamfer":
        return _prism(outline, z0 - 1, z1 + 1)
    # All outlines are convex, so the chamfered solid is a convex hull.
    inset = outline.buffer(-chamfer, join_style="mitre")
    lower = np.array(inset.exterior.coords)[:-1]
    upper = np.array(outline.exterior.coords)[:-1]
    points = np.vstack([
        np.column_stack([lower, np.full(len(lower), z0)]),
        np.column_stack([upper, np.full(len(upper), z0 + chamfer)]),
        np.column_stack([upper, np.full(len(upper), z1 + 1)]),
    ])
    return trimesh.convex.convex_hull(points)


# ── 2. Hollow base ───────────────────────────────────────────────────
def _ceiling(above: np.ndarray, region, reach: float, wall: float) -> float | None:
    """Highest cavity top under ``region`` that leaves ``wall`` of terrain."""
    x0, y0, x1, y1 = region.bounds
    near = above[(above[:, 0] >= x0 - reach) & (above[:, 0] <= x1 + reach)
                 & (above[:, 1] >= y0 - reach) & (above[:, 1] <= y1 + reach)]
    return float(near[:, 2].min()) - wall if len(near) else None


def _vent_channels(above: np.ndarray, cavity_fp, inner, outline: Polygon, floor_z: float,
                   wall: float, size: float, reach: float) -> list:
    """One channel per side (±x, ±y) from the cavity out through the shell.

    A channel starts ``size`` inside the cavity so it overlaps it, and is
    placed only where the cavity reaches the shell and the terrain above the
    shell leaves ``wall`` over the channel; the middle of the side is tried
    first, then a quarter of the side either way.
    """
    cx, cy = inner.centroid.x, inner.centroid.y
    minx, miny, maxx, maxy = outline.bounds
    far = 2 * max(maxx - minx, maxy - miny)
    band = outline.buffer(size, join_style="mitre").difference(inner.buffer(-size, join_style="mitre"))
    channels = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        quarter = (maxy - miny if dx else maxx - minx) / 4
        for offset in (0.0, quarter, -quarter):
            ox, oy = cx - dy * offset, cy + dx * offset
            strip = LineString([(ox, oy), (ox + dx * far, oy + dy * far)]).buffer(
                size / 2, cap_style="flat")
            channel = strip.intersection(band)
            if channel.is_empty or channel.geom_type != "Polygon":
                continue
            mouth = channel.intersection(inner)
            if mouth.is_empty or mouth.difference(cavity_fp).area > 0.01 * mouth.area:
                continue  # the cavity does not reach the shell here
            top = _ceiling(above, channel.difference(inner), reach, wall)
            if top is not None and top < floor_z + size:
                continue  # too little terrain over the shell
            channels.append(channel)
            break
    return channels


def _hollow(terrain: trimesh.Trimesh, outline: Polygon, floor_z: float, wall: float,
            report: dict, vent_size: float | None = None) -> trimesh.Trimesh:
    inner = outline.buffer(-wall, join_style="mitre")
    if inner.is_empty:
        return terrain
    # Vertices only on vertical faces (subdivided side walls) do not bound
    # the material above; every other one does.
    sloped = np.abs(terrain.face_normals[:, 2]) > 1e-3
    vertices = terrain.vertices[np.unique(terrain.faces[sloped])]
    above = vertices[vertices[:, 2] > floor_z + _EPS]
    if not len(above):
        return terrain
    edges = terrain.edges_unique_length
    reach = float(np.max(edges)) if len(edges) else wall
    reach = min(reach, 50.0) + wall
    cell = max(4.0, 3 * wall)
    minx, miny, maxx, maxy = inner.bounds
    boxes, footprints = [], []
    for x0 in np.arange(minx, maxx, cell):
        for y0 in np.arange(miny, maxy, cell):
            x1, y1 = min(x0 + cell, maxx), min(y0 + cell, maxy)
            ceiling = _ceiling(above, box(x0, y0, x1, y1), reach, wall)
            if ceiling is None or ceiling - floor_z < wall:
                continue
            footprint = box(x0, y0, x1, y1).intersection(inner)
            if footprint.is_empty or footprint.area < 1:
                continue
            boxes.append(_prism(footprint, floor_z - 1, ceiling))
            footprints.append(footprint)
    if not boxes:
        report["hollow"] = {"applied": False, "reason": "terrain too thin"}
        return terrain
    vents = []
    if vent_size:
        cavity_fp = unary_union(footprints).buffer(1e-6)
        vents = _vent_channels(above, cavity_fp, inner, outline, floor_z, wall, vent_size, reach)
        boxes += [_prism(channel, floor_z - 1, floor_z + vent_size) for channel in vents]
    cavity = _boolean("or", boxes) if len(boxes) > 1 else boxes[0]
    hollowed = _clip(terrain, cavity, "terrain", report, op="minus")
    report["hollow"] = {"applied": True, "removed_mm3": round(float(terrain.volume - hollowed.volume), 1)}
    if vent_size:
        report["hollow"]["vents"] = len(vents)
    return hollowed


# ── 3. Frame and labels ──────────────────────────────────────────────
def _nice_length(max_m: float) -> float:
    if max_m <= 0:
        return 0.0
    exponent = 10 ** math.floor(math.log10(max_m))
    for step in (5, 2, 1):
        if step * exponent <= max_m:
            return step * exponent
    return exponent


def _format_length(m: float) -> str:
    return f"{m / 1000:g} km" if m >= 1000 else f"{m:g} m"


def _north_arrow(size: float, stroke: float, rotation_deg: float):
    """The north arrow centred on (0, 0), pointing to north in the model."""
    arrow = Polygon([(0, size * 0.5), (size * 0.28, -size * 0.1), (0, size * 0.05), (-size * 0.28, -size * 0.1)])
    letter = strokefont.render("N", size * 0.3, stroke, x=-size * 0.1, y=-size * 0.5)
    mark = unary_union([arrow, letter]) if letter is not None else arrow
    # The patch is rotated clockwise by rotation_deg, so north points
    # rotation_deg counter-clockwise from the model's +y.
    return rotate2d(mark, rotation_deg, origin=(0, 0))


def _scale_marks(labels, ctx: dict, th: float, stroke: float, pad: float, room: float,
                 right: float, y: float) -> tuple[list, float]:
    """Scale bar and ratio ending at ``right``, the bar on baseline ``y``:
    the bar against the end, the ratio to its left on the bar's baseline, or
    either alone.  ``room`` is the length both may take.  Returns the shapes
    and the new right end (a pad left of the leftmost)."""
    shapes = []
    text_hh = th * 0.55
    ratio_w = 0.0
    if labels.scale_ratio:
        ratio = f"1:{ctx['denominator']:,}".replace(",", " ")
        ratio_w = strokefont.text_width(ratio, text_hh)
    if labels.scale_bar:
        length_m = _nice_length((room - (ratio_w + pad if labels.scale_ratio else 0)) / ctx["mm_per_m"])
        if length_m > 0:
            bar_mm = length_m * ctx["mm_per_m"]
            x1 = right
            bar = LineString([(x1 - bar_mm, y + th * 0.5), (x1 - bar_mm, y), (x1, y), (x1, y + th * 0.5)]) \
                .buffer(stroke / 2, join_style="mitre", cap_style="flat")
            text = _format_length(length_m)
            label = strokefont.render(text, text_hh, stroke,
                                      x=x1 - bar_mm / 2 - strokefont.text_width(text, text_hh) / 2,
                                      y=y + th * 0.5)
            shapes.extend([bar] + ([label] if label is not None else []))
            right -= bar_mm + pad
    if labels.scale_ratio:
        ratio_label = strokefont.render(ratio, text_hh, stroke, x=right - ratio_w, y=y - stroke / 2)
        if ratio_label is not None:
            shapes.append(ratio_label)
        right -= ratio_w + pad
    return shapes, right


def _text_line(text: str, h: float, th: float, stroke: float, min_line: float, room: float,
               y: float | None = None):
    """``text`` centred on x = 0, shrunk to fit ``room``, with its baseline
    at ``y`` (or centred on y = 0); returns the shapes (or None) and the
    height used."""
    width = strokefont.text_width(text, h)
    if width > room:
        h *= room / width
        width = room
    y = -h / 2 if y is None else y
    return strokefont.render(text, h, max(stroke * h / th, min_line * 1.5), x=-width / 2, y=y), h


def _frame_and_labels(shape: str, outline: Polygon, profile, ctx: dict, floor_z: float, report: dict):
    labels = profile.labels
    frame_w = labels.frame_width_mm
    th = labels.text_height_mm
    stroke = max(profile.printer.minimum_line_mm() * 2, th * 0.13)
    lines = []
    if labels.title and ctx.get("title"):
        lines.append((ctx["title"], th))
    if labels.coordinates:
        lat, lon = ctx["lat"], ctx["lon"]
        lines.append((f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'}  {abs(lon):.4f}° {'E' if lon >= 0 else 'W'}",
                      th * 0.6))
    marks = labels.scale_bar or labels.scale_ratio or labels.north_arrow
    has_labels = bool(lines) or marks
    if frame_w <= 0 and not has_labels:
        return {}, outline
    pad = max(2.0, th * 0.5)
    if shape in ("circle", "hexagon"):
        return _ring_frame_and_labels(shape, outline, profile, ctx, floor_z, report,
                                      lines, marks, stroke, pad)
    ring = outline.buffer(frame_w, join_style="mitre") if frame_w > 0 else outline
    minx, miny, maxx, maxy = ring.bounds
    band_h = 0.0
    if has_labels:
        text_h = sum(h for _t, h in lines) + th * 0.5 * max(0, len(lines) - 1)
        band_h = max(text_h, th * 1.6 if marks else 0) + 2 * pad
    shape = ring
    if band_h:
        shape = unary_union([ring, box(minx, miny - band_h, maxx, miny + _EPS)]).convex_hull
    frame_poly = shape.difference(outline)
    top = floor_z + profile.base.thickness_mm
    parts = {}
    if not frame_poly.is_empty and frame_poly.area > 1:
        parts["frame"] = _paint(_prism(frame_poly, floor_z, top), "frame")
    if not band_h:
        return parts, shape

    band_y0, band_y1 = miny - band_h + pad, miny - pad
    # The north arrow and scale bar sit a little in from the band's ends.
    side = 2 * pad
    left, right = minx + side, maxx - side
    shapes = []
    if labels.north_arrow:
        size = min(band_y1 - band_y0, th * 2.4)
        shapes.append(translate2d(_north_arrow(size, stroke, ctx["rotation_deg"]),
                                  left + size / 2, (band_y0 + band_y1) / 2))
        left += size + pad
    scale, right = _scale_marks(labels, ctx, th, stroke, pad, (right - left) * (0.35 if lines else 0.9),
                                right, band_y0 + stroke)
    shapes += scale
    y = band_y1
    for text, h in lines:
        h = min(h, h * (right - left) / max(strokefont.text_width(text, h), 1e-9))
        rendered, h = _text_line(text, h, th, stroke, profile.printer.minimum_line_mm(), right - left, y - h)
        y -= h
        if rendered is not None:
            shapes.append(translate2d(rendered, (left + right) / 2, 0))
        y -= th * 0.5
    _emboss(parts, shapes, frame_poly, top, profile)
    report["labels"] = {"band_mm": round(band_h, 2), "frame_mm": frame_w, "lines": len(lines)}
    return parts, shape


def _emboss(parts: dict, shapes: list, frame_poly, top: float, profile) -> None:
    emboss = unary_union(shapes).intersection(frame_poly.buffer(-0.3)) if shapes else None
    if emboss is not None and not emboss.is_empty:
        parts["label"] = _paint(_prism(emboss, top - _EPS, top + profile.labels.emboss_mm), "label")


# Label slots on a round frame: (centre angle in degrees counter-clockwise
# from east, angular span on a circle).  A hexagon (corners east and west)
# has an edge centred on each angle and uses the whole edge.
_SLOT_TITLE, _SLOT_SECOND = (270.0, 100.0), (90.0, 100.0)
_SLOT_ARROW = {"circle": (197.5, 45.0), "hexagon": (210.0, 60.0)}
_SLOT_SCALE = {"circle": (342.5, 45.0), "hexagon": (330.0, 60.0)}


def _wrap(geom, shape: str, angle_deg: float, mid: float, v_ref: float = 0.0):
    """Lay a drawing made in band coordinates onto a round frame.

    In band coordinates u runs along the band left to right and v towards
    the top of the text, with (0, 0) on the band's midline at the slot
    centre.  The midline is ``mid`` from the centre (the circle's radius or
    the hexagon's apothem).  Text reads left to right on both halves: below
    the centre its top points inwards, above it outwards.  On a circle the
    band bends along the arc, true to length at ``v = v_ref``.
    """
    import shapely

    t = math.radians(angle_deg)
    lower = math.sin(t) < 0
    sign = -1.0 if lower else 1.0
    normal = np.array([math.cos(t), math.sin(t)])
    tangent = np.array([-math.sin(t), math.cos(t)])

    def place(coords):
        u, v = coords[:, 0], coords[:, 1]
        d = mid + sign * v
        if shape == "circle":
            phi = t - sign * u / (mid + sign * v_ref)
            return np.column_stack([d * np.cos(phi), d * np.sin(phi)])
        return np.outer(d, normal) - sign * np.outer(u, tangent)

    if shape == "circle":
        geom = shapely.segmentize(geom, 0.25)
    return shapely.transform(geom, place)


def _ring_frame_and_labels(shape: str, outline: Polygon, profile, ctx: dict, floor_z: float,
                           report: dict, lines: list, marks: bool, stroke: float, pad: float):
    """Frame of a circle or hexagon: the outline offset by the frame width,
    plus a band all round for labels, which sit in slots along it.

    The title goes at the bottom and the coordinates at the top (or at the
    bottom without a title), the north arrow lower left and the scale lower
    right; text and scale bend with a circle and follow a hexagon's edges.
    """
    labels = profile.labels
    frame_w, th = labels.frame_width_mm, labels.text_height_mm
    heights = [h for _t, h in lines] + ([th * 1.6] if marks else [])
    band_h = max(heights) + 2 * pad if heights else 0.0
    width = frame_w + band_h
    shape_poly = outline.buffer(width, join_style="mitre")
    frame_poly = shape_poly.difference(outline)
    top = floor_z + profile.base.thickness_mm
    parts = {}
    if not frame_poly.is_empty and frame_poly.area > 1:
        parts["frame"] = _paint(_prism(frame_poly, floor_z, top), "frame")
    if not band_h:
        return parts, shape_poly

    # The outline's top is a circle's radius or a hexagon's apothem.
    mid = outline.bounds[3] + frame_w + band_h / 2
    content = band_h - 2 * pad
    inner = mid - content / 2

    def room(slot) -> float:
        _angle, span = slot
        length = inner * math.radians(span) if shape == "circle" else 2 * inner * math.tan(math.pi / 6)
        return max(length - 2 * pad, 0.0)

    min_line = profile.printer.minimum_line_mm()
    shapes = []
    for (text, h), slot in zip(lines, (_SLOT_TITLE, _SLOT_SECOND)):
        rendered, _h = _text_line(text, h, th, stroke, min_line, room(slot))
        if rendered is not None:
            shapes.append(_wrap(rendered, shape, slot[0], mid))
    if labels.north_arrow:
        angle = math.radians(_SLOT_ARROW[shape][0])
        size = min(content, th * 2.4)
        shapes.append(translate2d(_north_arrow(size, stroke, ctx["rotation_deg"]),
                                  mid * math.cos(angle), mid * math.sin(angle)))
    slot = _SLOT_SCALE[shape]
    y = -content / 2 + stroke
    scale, left = _scale_marks(labels, ctx, th, stroke, pad, room(slot), 0.0, y)
    if scale:
        # Centre the group on the slot; the bar is true to length.
        shift = -(left + pad) / 2
        shapes.extend(_wrap(translate2d(piece, shift, 0), shape, slot[0], mid, v_ref=y) for piece in scale)
    _emboss(parts, shapes, frame_poly, top, profile)
    report["labels"] = {"band_mm": round(band_h, 2), "frame_mm": frame_w, "lines": len(lines), "layout": "ring"}
    return parts, shape_poly


# ── 4. Tiles ─────────────────────────────────────────────────────────
def _cuts(lo: float, hi: float, usable: float) -> list[float]:
    n = max(1, math.ceil((hi - lo) / usable - 1e-9))
    return [lo + (hi - lo) * k / n for k in range(n + 1)]


def _features_along(segment: LineString, footprint, size: float, avoid=None) -> list[tuple[float, float]]:
    clipped = segment.intersection(footprint.buffer(-size))
    if avoid is not None and not avoid.is_empty:
        clipped = clipped.difference(avoid.buffer(size))
    pieces = [clipped] if clipped.geom_type == "LineString" else list(getattr(clipped, "geoms", []))
    points = []
    for piece in pieces:
        if piece.is_empty or piece.length < size:
            continue
        count = max(1, int(piece.length // 45))
        for k in range(count):
            p = piece.interpolate((k + 0.5) / count, normalized=True)
            points.append((p.x, p.y))
    return points


def _footprint(body: trimesh.Trimesh):
    """The body seen from above: the union of its upward faces."""
    import shapely

    up = body.face_normals[:, 2] > 1e-9
    triangles = body.vertices[body.faces[up]][:, :, :2]
    polygons = shapely.polygons(triangles)
    polygons = polygons[shapely.area(polygons) > 1e-12]
    return shapely.union_all(polygons).buffer(0)


def _outline_prism(outline, z0: float, z1: float) -> trimesh.Trimesh | None:
    """The tile region over ``outline``, or None if no valid volume results."""
    prism, _split = unpinch(_prism(outline, z0, z1))
    return prism if prism.is_volume else None


def _seam_outlines(parts: dict[str, trimesh.Trimesh], cells: dict, xs: list[float],
                   ys: list[float], margin: float, grow: float, report: dict,
                   z0: float, z1: float) -> tuple[dict, object]:
    """Tile outlines whose seams bend around objects lying near them.

    An object (a connected body of any part but the terrain) that crosses a
    seam goes whole to the tile holding most of it, when it lies within that
    tile's rectangle grown by ``margin``; the tile's outline, terrain and
    base included, follows it (grown by the assembly gap ``grow``, so the
    hole it sits in moves with it).  Larger objects are cut by the straight
    seam.  An object whose bend would leave a tile outline that is no valid
    volume (e.g. touching itself at a point) is cut straight too.  Returns
    the outline per cell and the union of moved footprints.
    """
    seams_x, seams_y = xs[1:-1], ys[1:-1]
    stats = {"seam_margin_mm": margin, "kept_whole": 0, "cut_straight": 0, "rejected": 0}
    report["tiles"]["seams"] = stats
    if margin <= 0:
        return cells, None, parts, {}
    candidates = []
    for name, part in parts.items():
        if name == "terrain" or part.is_empty:
            continue
        x0, y0, _z0 = part.bounds[0]
        x1, y1, _z1 = part.bounds[1]
        if not (any(x0 < x < x1 for x in seams_x) or any(y0 < y < y1 for y in seams_y)):
            continue
        bodies = split_mesh(part)
        for index, body in enumerate(bodies):
            (x0, y0, _z0), (x1, y1, _z1) = body.bounds
            if any(x0 < x < x1 for x in seams_x) or any(y0 < y < y1 for y in seams_y):
                candidates.append((name, bodies, index))
    moved = []
    for name, bodies, index in candidates:
        body = bodies[index]
        (x0, y0, _z0), (x1, y1, _z1) = body.bounds
        near = all(abs(x - x0) <= margin or abs(x1 - x) <= margin or not x0 < x < x1 for x in seams_x) \
            and all(abs(y - y0) <= margin or abs(y1 - y) <= margin or not y0 < y < y1 for y in seams_y)
        # Only a closed body can be handed to a tile whole.
        shape = _footprint(body) if near and unpinch(body)[0].is_volume else None
        if shape is None or shape.is_empty:
            stats["cut_straight"] += 1
            continue
        if grow > 0:
            shape = shape.buffer(grow, join_style="mitre")
        shares = {key: shape.intersection(cell).area for key, cell in cells.items()}
        owner = max(shares, key=shares.get)
        cx0, cy0, cx1, cy1 = cells[owner].bounds
        sx0, sy0, sx1, sy1 = shape.bounds
        if sum(1 for area in shares.values() if area > 1e-9) < 2:
            continue
        if sx0 < cx0 - margin or sy0 < cy0 - margin or sx1 > cx1 + margin or sy1 > cy1 + margin:
            stats["cut_straight"] += 1
            continue
        moved.append((shape.area, owner, shape, name, bodies, index))
    outlines = dict(cells)
    kept, whole = [], {}
    # Larger objects first, so a smaller one overlapping it stays whole.
    for _area, owner, shape, name, bodies, index in sorted(moved, key=lambda item: -item[0]):
        trial = {key: (outline.union(shape) if key == owner else outline.difference(shape))
                 for key, outline in outlines.items() if outline.intersects(shape)}
        if all(_outline_prism(outline, z0, z1) is not None for outline in trial.values()):
            outlines.update(trial)
            kept.append(shape)
            whole.setdefault(name, (bodies, {}))[1][index] = owner
        else:
            stats["rejected"] += 1
    stats["kept_whole"] = len(kept)
    # Bodies kept whole skip the clip (it would cut them along their own
    # walls); the rest of each part is clipped as usual.
    rest, given = dict(parts), {}
    for name, (bodies, owners) in whole.items():
        others = [body for index, body in enumerate(bodies) if index not in owners]
        rest[name] = _paint(trimesh.util.concatenate(others), name) if others else trimesh.Trimesh()
        for index, owner in owners.items():
            given.setdefault(owner, {}).setdefault(name, []).append(bodies[index])
    return outlines, (unary_union(kept) if kept else None), rest, given


def _tile(parts: dict[str, trimesh.Trimesh], footprint, profile, floor_z: float, top_z: float,
          report: dict):
    tiling = profile.tiling
    bed_w = profile.printer.bed_width_mm - tiling.margin_mm
    bed_d = profile.printer.bed_depth_mm - tiling.margin_mm
    minx, miny, maxx, maxy = footprint.bounds
    w, h = maxx - minx, maxy - miny
    straight = math.ceil(w / bed_w) * math.ceil(h / bed_d)
    turned = math.ceil(w / bed_d) * math.ceil(h / bed_w)
    usable_x, usable_y = (bed_w, bed_d) if straight <= turned else (bed_d, bed_w)
    xs, ys = _cuts(minx, maxx, usable_x), _cuts(miny, maxy, usable_y)
    # A tile may grow by the seam margin past each of its seams: leave room.
    seam = tiling.seam_margin_mm
    if len(xs) > 2 and seam > 0:
        xs = _cuts(minx, maxx, max(usable_x - 2 * seam, usable_x / 2))
    if len(ys) > 2 and seam > 0:
        ys = _cuts(miny, maxy, max(usable_y - 2 * seam, usable_y / 2))
    nx, ny = len(xs) - 1, len(ys) - 1
    report["tiles"] = {"columns": nx, "rows": ny, "join": tiling.join}
    if nx * ny == 1:
        return None

    base = profile.base.thickness_mm
    join = tiling.join
    if join == "pins" and base < tiling.pin_diameter_mm + 1.2:
        report["tiles"]["fallback"] = "base too thin for pins; joined flat"
        join = "butt"
    if join == "dovetails" and base < 2.0:
        report["tiles"]["fallback"] = "base too thin for dovetails; joined flat"
        join = "butt"
    far = 1e4
    z_lo, z_hi = floor_z - 1, top_z + 1

    def bound(values, i):
        return -far if i == 0 else (far if i == len(values) - 1 else values[i])

    cells = {(i, j): box(bound(xs, i), bound(ys, j), bound(xs, i + 1), bound(ys, j + 1))
             for i in range(nx) for j in range(ny)}
    output = profile.output
    grow = output.assembly_horizontal_gap_mm if output.assembly_gap_enabled else 0.0
    outlines, moved, parts, given = _seam_outlines(parts, cells, xs, ys, seam, grow, report, z_lo, z_hi)
    regions = {key: [_outline_prism(outline, z_lo, z_hi) if moved is not None else _prism(outline, z_lo, z_hi)]
               for key, outline in outlines.items()}
    subtract = {key: [] for key in regions}
    holes = []
    pins = 0
    size = tiling.dovetail_mm
    tab_top = floor_z + max(1.2, base * 0.6)

    def seam_features(a, b, segment, axis):
        nonlocal pins
        for px, py in _features_along(segment, footprint, size if join == "dovetails" else tiling.pin_diameter_mm,
                                      avoid=moved):
            if join == "pins":
                r = (tiling.pin_diameter_mm + tiling.pin_clearance_mm) / 2
                cylinder = trimesh.creation.cylinder(radius=r, height=tiling.pin_length_mm + 1, sections=24)
                cylinder.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis + [0]))
                cylinder.apply_translation([px, py, floor_z + base / 2])
                holes.append(cylinder)
                pins += 1
            elif join == "dovetails":
                # Narrow neck on the seam, wide head inside the neighbour.
                d, neck = size, size * 0.6
                local = Polygon([(-_EPS, -neck / 2), (d, -d / 2), (d, d / 2), (-_EPS, neck / 2)])
                if axis == [0, 1]:
                    local = rotate2d(local, 90, origin=(0, 0))
                tab = translate2d(local, px, py)
                regions[a].append(_prism(tab, z_lo, tab_top))
                c = tiling.dovetail_clearance_mm
                subtract[b].append(_prism(tab.buffer(c, join_style="mitre"), z_lo, tab_top + c))

    for i in range(nx - 1):
        for j in range(ny):
            seam_features((i, j), (i + 1, j), LineString([(xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1])]), [1, 0])
    for i in range(nx):
        for j in range(ny - 1):
            seam_features((i, j), (i, j + 1), LineString([(xs[i], ys[j + 1]), (xs[i + 1], ys[j + 1])]), [0, 1])

    tiles = []
    for (i, j), pieces in sorted(regions.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        progress.checkpoint()
        region = _boolean("or", pieces) if len(pieces) > 1 else pieces[0]
        if subtract[(i, j)]:
            region = _boolean("minus", [region, *subtract[(i, j)]])
        tile_parts = {}
        for name, part in parts.items():
            clipped = _drop_scraps(_clip(part, region, name, report), report)
            for hole in holes:
                if not clipped.is_empty and _bounds_overlap(clipped.bounds, hole.bounds):
                    clipped = _clip(clipped, hole, name, report, op="minus")
            whole = given.get((i, j), {}).get(name, [])
            if whole:
                clipped = _paint(trimesh.util.concatenate(([] if clipped.is_empty else [clipped]) + whole), name)
            if not clipped.is_empty:
                tile_parts[name] = clipped
        if tile_parts:
            # Columns A, B, … west to east; rows 1, 2, … north to south.
            tiles.append((f"{chr(65 + i)}{ny - j}", _concat(tile_parts)))

    extras = {}
    if pins:
        d, length = tiling.pin_diameter_mm, tiling.pin_length_mm
        row = []
        for k in range(pins):
            pin = trimesh.creation.cylinder(radius=d / 2, height=length, sections=24)
            pin.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [1, 0, 0]))
            pin.apply_translation([0, k * (d + 3), d / 2])
            row.append(pin)
        extras["pins"] = _paint(trimesh.util.concatenate(row), "frame")
    report["tiles"].update({"count": len(tiles), "pins": pins, "applied_join": join})
    readme = _readme(tiles, nx, ny, join, pins, tiling)
    return tiles, extras, readme


def _readme(tiles, nx, ny, join, pins, tiling) -> str:
    grid = "\n".join("  " + "  ".join(f"{chr(65 + i)}{r}" for i in range(nx)) for r in range(1, ny + 1))
    how = {
        "butt": "Tiles meet with flat faces: glue them edge to edge.",
        "pins": (f"Insert the {pins} pins ({tiling.pin_diameter_mm:g} × {tiling.pin_length_mm:g} mm, "
                 "pins file) into the matching holes, then press neighbouring tiles together."),
        "dovetails": "Slide each tile's dovetail tabs into the slots of its east or north neighbour.",
    }[join]
    return (
        "PrintPatch 3D — tiled model\n\n"
        f"{len(tiles)} tiles in {ny} row(s) × {nx} column(s), seen from above with north up:\n\n"
        f"{grid}\n\n"
        "Columns A, B, … run west to east; rows 1, 2, … north to south.\n"
        f"{how}\n"
        "Print every tile with its underside on the bed.\n"
    )


# ── Entry point ──────────────────────────────────────────────────────
def needs_finishing(profile, shape: str) -> bool:
    return (shape != "rectangle" or profile.base.edge != "straight" or profile.base.hollow
            or profile.labels.frame_width_mm > 0 or profile.labels.any_label()
            or profile.tiling.join != "none")


def finish(mesh: trimesh.Trimesh, *, profile, shape: str, width_mm: float, height_mm: float,
           ctx: dict) -> Finished:
    report: dict = {}
    if mesh.is_empty or not needs_finishing(profile, shape):
        return Finished([("model", mesh)], mesh, report=report)
    floor_z, top_z = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    single = profile.output.assembly_mode == "single_watertight_solid"
    parts = {"terrain": _paint(mesh.copy(), "terrain")} if single else split_parts(mesh)
    outline = outline_polygon(shape, width_mm, height_mm)

    if shape != "rectangle" or profile.base.edge != "straight":
        progress.checkpoint()
        region = _shape_region(outline, floor_z, top_z, profile.base.edge, profile.base.chamfer_mm)
        parts = {name: _clip(part, region, name, report) for name, part in parts.items()}
        parts = {k: v for k, v in parts.items() if not v.is_empty}
        report["shape"] = {"shape": shape, "edge": profile.base.edge}

    if profile.base.hollow and "terrain" in parts:
        progress.checkpoint()
        parts["terrain"] = _hollow(parts["terrain"], outline, floor_z, profile.base.hollow_wall_mm, report,
                                   vent_size=profile.base.vent_size_mm if profile.base.vents else None)

    progress.checkpoint()
    added, footprint = _frame_and_labels(shape, outline, profile, ctx, floor_z, report)
    if single and added:
        # One solid: frame and labels join the model.
        merged = _boolean("or", [parts["terrain"], *added.values()])
        parts = {"terrain": _paint(merged, "terrain")}
    else:
        parts.update(added)

    assembled = _concat(parts)
    if profile.tiling.join != "none":
        progress.checkpoint()
        tiled = _tile(parts, footprint, profile, floor_z, float(assembled.bounds[1][2]), report)
        if tiled:
            tiles, extras, readme = tiled
            return Finished(tiles, assembled, extras, readme, report)
    return Finished([("model", assembled)], assembled, report=report)
