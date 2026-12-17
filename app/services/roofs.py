"""Roof shapes from the Simple 3D Buildings ``roof:*`` tags.

Every roof is a height field over its footprint, in local metres, with
``z = 0`` at the eaves. A roof *model* is a list of planar regions
``(polygon, (a, b, c))`` with ``z = a x + b y + c``, covering the member's
full footprint; ``roof_surface`` clips it to the piece being drawn and
triangulates it with shared vertices, so a clipped building keeps its ridge
where the full building has it.

Two builders make the regions:

* *Planes* for directional roofs (skillion, saltbox, gambrel, round, and
  gabled, half-hipped, hipped, mansard and pyramidal on rectangular
  footprints): the roof is the minimum of a few planes laid out in the
  footprint's oriented rectangle, so ridges and hips are exact.
* *Rings* for radial roofs (dome, onion, cone, and the hipped family on
  other footprints): inward mitred offsets of the footprint, which follow
  its straight skeleton, each at the height of a profile. One ridge over
  the oriented rectangle would leave an L-shaped or courtyard building
  without a ridge over its wings, so gabled and half-hipped roofs there
  are drawn hipped, each wing with its own ridge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .measurements import parse_osm_length

FLAT = "flat"
DIRECTIONAL = {"skillion", "gabled", "saltbox", "gambrel", "round",
               "half-hipped", "hipped", "mansard", "pyramidal"}
RADIAL = {"dome", "onion", "cone"}
SUPPORTED = DIRECTIONAL | RADIAL
_ALIASES = {"half_hipped": "half-hipped", "halfhipped": "half-hipped",
            "pyramid": "pyramidal", "domed": "dome", "conical": "cone"}

# Default pitch, or rise over the half width for curved roofs, when no
# roof:height, roof:levels or roof:angle is mapped.
_DEFAULT_ANGLE_DEG = {
    "skillion": 15.0, "gabled": 30.0, "saltbox": 30.0, "half-hipped": 30.0,
    "hipped": 30.0, "pyramidal": 40.0, "gambrel": 45.0, "mansard": 50.0,
}
_DEFAULT_RISE = {"round": 1.0, "dome": 1.0, "onion": 1.5, "cone": 2.0}
# Footprint share of its oriented rectangle above which these roofs use
# exact planes instead of offset rings.
_RECTANGULAR_SHARE = 0.92
_RINGS_UNLESS_RECTANGULAR = {"gabled", "half-hipped", "hipped", "mansard", "pyramidal"}
_COMPASS = {name: index * 22.5 for index, name in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}
_MIN_ROOF_M = 0.05


@dataclass
class RoofModel:
    shape: str
    height_m: float
    # Planar regions: polygons with ``z = a x + b y + c``.
    regions: list[tuple[Any, tuple[float, float, float]]] = field(default_factory=list)
    # Ring triangles ``(n, 3, 3)``: already a conforming mesh, so the ones a
    # clip leaves whole need no noding.
    triangles: Any = None


def roof_shape(tags: dict[str, Any]) -> tuple[str, str | None]:
    """Return ``(shape, unsupported_value)``; unknown shapes draw flat."""
    raw = str(tags.get("roof:shape") or "").strip().lower()
    if not raw or raw == FLAT:
        return FLAT, None
    shape = _ALIASES.get(raw, raw)
    if shape in SUPPORTED:
        return shape, None
    return FLAT, raw


def _direction(tags) -> float | None:
    raw = str(tags.get("roof:direction") or "").strip().upper()
    if not raw:
        return None
    if raw in _COMPASS:
        return _COMPASS[raw]
    try:
        value = float(raw)
    except ValueError:
        return None
    return value % 360.0 if math.isfinite(value) else None


def _angle(tags) -> float | None:
    try:
        value = float(str(tags.get("roof:angle") or "").strip())
    except ValueError:
        return None
    return value if 0.0 < value < 89.0 else None


def _polygons(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [p for item in getattr(geometry, "geoms", []) for p in _polygons(item)]


# ---------------------------------------------------------------------------
# Frames

@dataclass
class _Frame:
    """Oriented rectangle: ``u`` along the ridge, ``v`` across it."""
    centre: tuple[float, float]
    u: tuple[float, float]
    v: tuple[float, float]
    half_length: float  # along u
    half_width: float  # along v

    def plane(self, alpha: float, beta: float, gamma: float):
        """World plane for ``z = alpha U + beta V + gamma`` in frame coords."""
        (cx, cy), (ux, uy), (vx, vy) = self.centre, self.u, self.v
        a = alpha * ux + beta * vx
        b = alpha * uy + beta * vy
        return (a, b, gamma - a * cx - b * cy)


def _frame(polygon, direction_deg: float | None, orientation: str) -> _Frame:
    import numpy as np

    coords = np.asarray(polygon.exterior.coords)[:-1]
    if direction_deg is not None:
        # roof:direction points down the slope, across the ridge.
        angle = math.radians(direction_deg)
        v = np.array([math.sin(angle), math.cos(angle)])
        u = np.array([-v[1], v[0]])
    else:
        rectangle = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
        first, second = rectangle[1] - rectangle[0], rectangle[2] - rectangle[1]
        long_side = first if np.linalg.norm(first) >= np.linalg.norm(second) else second
        u = long_side / max(np.linalg.norm(long_side), 1e-12)
        if orientation == "across":
            u = np.array([-u[1], u[0]])
        v = np.array([-u[1], u[0]])
    pu, pv = coords @ u, coords @ v
    cu, cv = (pu.min() + pu.max()) / 2.0, (pv.min() + pv.max()) / 2.0
    centre = cu * u + cv * v
    return _Frame((float(centre[0]), float(centre[1])), (float(u[0]), float(u[1])),
                  (float(v[0]), float(v[1])),
                  float(pu.max() - pu.min()) / 2.0, float(pv.max() - pv.min()) / 2.0)


def _is_rectangular(polygon) -> bool:
    if polygon.interiors:
        return False
    rectangle = polygon.minimum_rotated_rectangle
    return rectangle.area > 0 and polygon.area / rectangle.area >= _RECTANGULAR_SHARE


def _uses_rings(shape: str, polygon) -> bool:
    return shape in RADIAL or (
        shape in _RINGS_UNLESS_RECTANGULAR and not _is_rectangular(polygon))


def _inradius(polygon) -> float:
    """Largest inward offset that leaves something (bisection on buffers)."""
    low, high = 0.0, math.sqrt(polygon.area)
    for _ in range(18):
        middle = (low + high) / 2.0
        if polygon.buffer(-middle, join_style="mitre", mitre_limit=50.0).is_empty:
            high = middle
        else:
            low = middle
    return low


# ---------------------------------------------------------------------------
# Heights

def roof_height(shape: str, tags: dict[str, Any], geometry_m, interval_m: float,
                floor_height_m: float) -> tuple[float, str]:
    """Return ``(roof height, source)`` clamped to the volume's interval."""
    if shape == FLAT:
        return 0.0, "flat"
    explicit = parse_osm_length(tags.get("roof:height"))
    if explicit is not None:
        height, source = explicit, "roof:height"
    else:
        levels = None
        try:
            raw = str(tags.get("roof:levels", "")).strip()
            if raw and float(raw) > 0:
                levels = float(raw)
        except ValueError:
            levels = None
        if levels is not None:
            height, source = levels * floor_height_m, "roof:levels"
        else:
            polygons = sorted(_polygons(geometry_m), key=lambda p: -p.area)
            if not polygons:
                return 0.0, "flat"
            polygon = polygons[0]
            frame = _frame(polygon, _direction(tags), _orientation(tags))
            if _uses_rings(shape, polygon):
                reach = _inradius(polygon)
            elif shape == "pyramidal":
                reach = min(frame.half_width, frame.half_length)
            elif shape == "skillion":
                reach = 2.0 * frame.half_width
            else:
                reach = frame.half_width
            angle = _angle(tags)
            if angle is not None:
                height, source = math.tan(math.radians(angle)) * reach, "roof:angle"
            elif shape in _DEFAULT_RISE:
                height, source = _DEFAULT_RISE[shape] * reach, "shape_default"
            else:
                height = math.tan(math.radians(_DEFAULT_ANGLE_DEG[shape])) * reach
                source = "shape_default"
    height = min(height, max(interval_m, 0.0))
    if height < _MIN_ROOF_M:
        return 0.0, "too_low"
    return height, source


def _orientation(tags) -> str:
    return "across" if str(tags.get("roof:orientation", "")).strip().lower() == "across" else "along"


# ---------------------------------------------------------------------------
# Planes

def _inset_planes(profile, wall: float, sign: float, across: bool):
    """Planes of a concave profile ``[(inset, z)]`` measured from one wall.

    ``wall`` is the half extent along the axis (W across, L along), so the
    inset of a point is ``wall - sign * coordinate``.
    """
    planes = []
    for (s0, z0), (s1, z1) in zip(profile, profile[1:]):
        k = (z1 - z0) / (s1 - s0)
        # z = z0 + k * (wall - sign * coordinate - s0)
        gamma = z0 + k * (wall - s0)
        planes.append((0.0, -k * sign, gamma) if across else (-k * sign, 0.0, gamma))
    return planes


def _directional_planes(shape: str, frame: _Frame, height: float):
    W = max(frame.half_width, 1e-6)
    L = max(frame.half_length, 1e-6)
    h = height
    if shape == "skillion":
        # High at the back (V = -W), low at the front (V = +W).
        planes = [(0.0, -h / (2 * W), h / 2.0)]
    elif shape == "saltbox":
        ridge = -W / 3.0
        planes = [(0.0, h / (ridge + W), h * W / (ridge + W)),
                  (0.0, -h / (W - ridge), h * W / (W - ridge))]
    else:
        if shape == "gambrel":
            side = [(0.0, 0.0), (0.5 * W, 0.7 * h), (W, h)]
        elif shape == "mansard":
            side = [(0.0, 0.0), (0.2 * W, 0.7 * h), (W, h)]
        elif shape == "round":
            steps = 8
            side = [(W * (1 - math.cos(math.pi / 2 * k / steps)), h * math.sin(math.pi / 2 * k / steps))
                    for k in range(steps + 1)]
        elif shape == "pyramidal":
            side = [(0.0, 0.0), (W, h)]
        else:
            side = [(0.0, 0.0), (W, h)]
        planes = []
        for sign in (1.0, -1.0):
            planes.extend(_inset_planes(side, W, sign, across=True))
        ends = None
        if shape == "hipped":
            ends = [(0.0, 0.0), (W, h)]
        elif shape == "half-hipped":
            ends = [(0.0, 0.5 * h), (W, 1.5 * h)]
        elif shape == "mansard":
            ends = side
        elif shape == "pyramidal":
            ends = [(0.0, 0.0), (L, h)]
        if ends is not None:
            for sign in (1.0, -1.0):
                planes.extend(_inset_planes(ends, L, sign, across=False))
    return [frame.plane(*plane) for plane in planes]


def _min_plane_regions(polygon, planes):
    """Regions of ``polygon`` where each plane is the lowest."""
    from shapely.geometry import Polygon

    minx, miny, maxx, maxy = polygon.bounds
    pad = 10.0 * (maxx - minx + maxy - miny + 1.0)
    big = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    regions = []
    for i, (a, b, c) in enumerate(planes):
        region = polygon
        for j, (a2, b2, c2) in enumerate(planes):
            if i == j or region.is_empty:
                continue
            # Keep (a - a2) x + (b - b2) y + (c - c2) <= 0.
            half = _half_plane(a - a2, b - b2, c - c2, big)
            if half is None:
                # Parallel planes: keep all or nothing; ties go to the lower index.
                if c - c2 > 1e-12 or (abs(c - c2) <= 1e-12 and j < i):
                    region = Polygon()
                continue
            region = region.intersection(half)
        for piece in _polygons(region):
            if piece.area > 1e-9:
                regions.append((piece, (a, b, c)))
    return regions


def _half_plane(a, b, c, big):
    """Polygon of ``a x + b y + c <= 0`` within ``big``, or None if a = b = 0."""
    from shapely.geometry import Polygon

    if abs(a) < 1e-15 and abs(b) < 1e-15:
        return None
    minx, miny, maxx, maxy = big
    corners = [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]
    result = []
    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        fp, fq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if fp <= 0:
            result.append(p)
        if (fp < 0) != (fq < 0) and fp != fq:
            t = fp / (fp - fq)
            result.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return Polygon(result) if len(result) >= 3 else Polygon()


# ---------------------------------------------------------------------------
# Rings

def _radial_profile(shape: str):
    if shape == "dome":
        return lambda t: math.sqrt(max(0.0, 1.0 - (1.0 - t) ** 2))
    if shape == "onion":
        table = [(0.0, 0.0), (0.05, 0.3), (0.2, 0.5), (0.4, 0.62), (0.6, 0.7),
                 (0.75, 0.78), (0.88, 0.88), (1.0, 1.0)]

        def onion(t):
            for (t0, z0), (t1, z1) in zip(table, table[1:]):
                if t <= t1:
                    return z0 + (z1 - z0) * (t - t0) / (t1 - t0)
            return 1.0
        return onion
    if shape == "mansard":
        return lambda t: 0.7 * t / 0.3 if t <= 0.3 else 0.7 + 0.3 * (t - 0.3) / 0.7
    return lambda t: t  # hipped, pyramidal, cone


def _ring_triangles(polygon, shape: str, height: float, step_m: float):
    """Triangles ``(n, 3, 3)`` of a radial roof between inward offset rings."""
    import numpy as np
    import shapely

    reach = _inradius(polygon)
    if reach <= 1e-6:
        return np.zeros((0, 3, 3))
    curved = shape in ("dome", "onion")
    step = min(step_m, reach / (8.0 if curved else 2.0))
    step = max(step, reach / 200.0)
    profile = _radial_profile(shape)
    levels: dict[tuple[float, float], float] = {}

    def remember(geometry, z):
        for x, y in shapely.get_coordinates(geometry):
            levels.setdefault((round(x, 6), round(y, 6)), z)

    distances = [step * k for k in range(1, int(reach / step) + 1) if step * k < reach]
    # Close in on the ridge so a non-convex core is a thin sliver near the top.
    if not distances or distances[-1] < 0.97 * reach:
        distances.append(0.97 * reach)
    rings = [(polygon, 0.0)]
    remember(polygon, 0.0)
    for distance in distances:
        inner = polygon.buffer(-distance, join_style="mitre", mitre_limit=50.0)
        if inner.is_empty:
            break
        z = height * profile(distance / reach)
        remember(inner, z)
        rings.append((inner, z))

    flat = []
    for (outer, _z), (inner, _z_inner) in zip(rings, rings[1:]):
        flat.append(_triangles(outer.difference(inner)))
    core = rings[-1][0]
    apex_z = height * profile(1.0)
    apex = []
    for piece in _polygons(core):
        if not piece.interiors and piece.area / max(piece.convex_hull.area, 1e-12) > 0.98:
            centre = piece.centroid
            coords = np.asarray(piece.exterior.coords)[:-1]
            for p, q in zip(coords, np.roll(coords, -1, axis=0)):
                apex.append([[*p, np.nan], [*q, np.nan], [centre.x, centre.y, apex_z]])
        else:
            flat.append(_triangles(piece))
    flat = np.concatenate([item for item in flat if len(item)] or [np.zeros((0, 3, 2))])
    result = np.concatenate([flat, np.full((len(flat), 3, 1), np.nan)], axis=2)
    if apex:
        result = np.concatenate([result, np.asarray(apex, dtype=float)])
    missing = np.isnan(result[:, :, 2])
    for t, k in zip(*np.nonzero(missing)):
        x, y = result[t, k, :2]
        z = levels.get((round(x, 6), round(y, 6)))
        if z is None:
            d = polygon.boundary.distance(shapely.Point(x, y))
            z = height * profile(min(1.0, d / reach))
        result[t, k, 2] = z
    return result


def _triangles(geometry):
    """Constrained Delaunay triangles of a polygon as ``(n, 3, 2)``."""
    import numpy as np
    import shapely

    result = []
    for polygon in _polygons(geometry):
        if polygon.area <= 1e-12:
            continue
        triangles = shapely.constrained_delaunay_triangles(polygon)
        coords = shapely.get_coordinates(triangles)
        if len(coords):
            result.append(coords.reshape(-1, 4, 2)[:, :3])
    return np.concatenate(result) if result else np.zeros((0, 3, 2))


def _planes_through(triangles):
    """Planes ``(a, b, c)`` through triangles ``(n, 3, 3)``; NaN if vertical."""
    import numpy as np

    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -normal[:, 0] / normal[:, 2]
        b = -normal[:, 1] / normal[:, 2]
    c = triangles[:, 0, 2] - a * triangles[:, 0, 0] - b * triangles[:, 0, 1]
    planes = np.stack([a, b, c], axis=1)
    planes[np.abs(normal[:, 2]) < 1e-12] = np.nan
    return planes


# ---------------------------------------------------------------------------
# Public API

def roof_model(shape: str, tags: dict[str, Any], geometry_m, height_m: float,
               step_m: float) -> RoofModel | None:
    """The roof over the member's full metric footprint."""
    import numpy as np

    if shape == FLAT or height_m < _MIN_ROOF_M:
        return None
    model = RoofModel(shape, height_m)
    rings = []
    for polygon in _polygons(geometry_m):
        if _uses_rings(shape, polygon):
            rings.append(_ring_triangles(polygon, shape, height_m, step_m))
        else:
            frame = _frame(polygon, _direction(tags), _orientation(tags))
            planes = _directional_planes(shape, frame, height_m)
            model.regions.extend(_min_plane_regions(polygon, planes))
    rings = [item for item in rings if len(item)]
    if rings:
        model.triangles = np.concatenate(rings)
    return model if model.regions or model.triangles is not None else None


def roof_surface(model: RoofModel, clip_m):
    """Triangulated roof over ``clip_m``: ``(vertices, faces)`` with eaves at 0.

    Vertices are shared wherever pieces meet, so closing the surface down
    gives a watertight solid. Returns None when nothing is left.
    """
    import numpy as np
    import shapely
    from shapely.ops import polygonize, unary_union

    pieces = []  # clipped planar pieces, to node together
    for region, plane in model.regions:
        if region.intersects(clip_m):
            pieces.extend((piece, plane) for piece in _polygons(region.intersection(clip_m))
                          if piece.area > 1e-9)
    whole = np.zeros((0, 3, 3))
    if model.triangles is not None:
        triangles = model.triangles
        footprints = shapely.polygons(triangles[:, :, :2])
        shapely.prepare(clip_m)
        covered = shapely.covers(clip_m, footprints)
        whole = triangles[covered]
        cut = ~covered & shapely.intersects(clip_m, footprints)
        planes = _planes_through(triangles[cut])
        for footprint, plane in zip(footprints[cut], planes):
            if np.isnan(plane).any():
                continue
            pieces.extend((piece, tuple(plane)) for piece in _polygons(footprint.intersection(clip_m))
                          if piece.area > 1e-9)
    if not pieces and not len(whole):
        return None
    batches = [whole]
    if pieces:
        # Node every clipped boundary together so neighbours share vertices.
        lines = unary_union([piece.boundary for piece, _plane in pieces])
        tree = shapely.STRtree([piece for piece, _plane in pieces])
        for face in polygonize(lines):
            if face.area <= 1e-9:
                continue
            hits = tree.query(face.representative_point(), predicate="intersects")
            if not len(hits):
                continue  # a hole of the footprint
            a, b, c = pieces[int(hits[0])][1]
            flat = _triangles(face)
            z = a * flat[:, :, 0] + b * flat[:, :, 1] + c
            batches.append(np.concatenate([flat, z[:, :, None]], axis=2))
    triangles = np.concatenate([item for item in batches if len(item)])
    triangles[:, :, 2] = np.clip(triangles[:, :, 2], 0.0, model.height_m)
    points = triangles.reshape(-1, 3)
    keys = np.round(points[:, :2], 7)
    _unique, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    vertices = points[first]
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return (vertices.tolist(), faces.tolist()) if len(faces) else None
