"""One vertical profile for the road network and one for the railway network.

Every way that is drawn on the ground or as a bridge is sampled along its
centre line every few metres. Ways that share an OSM node share the sample
there, so all ways meeting at a node get one height, whatever their kind.

Heights are tops: the top of the road or rail insert on the ground, the top
of the deck on a bridge. The solve:

1. A ground sample's own height is the DEM minus the family's recess.
2. Where a bridge passes over something (a road, a railway, water, or a
   bridge on a lower layer) it needs clearance plus deck thickness there.
   A bridge with nothing mapped below gets the default clearance at its
   middle. These are the anchors.
3. From every anchor the height may fall by at most the family's ramp grade
   per metre. A ground sample below that envelope is raised onto it: the
   ramp continues onto the approach roads instead of ending in a step.
4. A bridge is a taut string over its anchors: straight between them, never
   below the ground height, joined to the ground samples at its ends.

OSM ``layer`` only orders a bridge over a lower bridge; it never lifts a way
on its own.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .geo import feature_step_m, lonlat_to_m
from .geometry_errors import FALLBACK, record
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS

FAMILIES = ("road", "railway")

_DEFAULT_CLEARANCE_M = {"road": 4.5, "railway": 6.0, "water": 2.0, "default": 1.0}


def _key(lon: float, lat: float) -> tuple[float, float]:
    return (round(float(lon), 10), round(float(lat), 10))


def _layer(tags: dict) -> int:
    try:
        return int(str(tags.get("layer", "0")).strip())
    except ValueError:
        return 0


def transport_kind(feature) -> tuple[str, str] | None:
    """Return (family, "surface" | "bridge") for a way in the profile."""
    from .features import _SURFACE_RAILWAY_TYPES, _is_crossing, _railway_omission_reason, _road_vertical_kind

    tags = feature.tags
    if feature.rule.family == "road" and tags.get("highway"):
        if _is_crossing(tags) or tags.get("area") == "yes":
            return None
        kind = _road_vertical_kind(tags)
        if kind in ("surface", "bridge"):
            return "road", kind
        return None
    if tags.get("railway") in _SURFACE_RAILWAY_TYPES:
        reason = _railway_omission_reason(tags)
        if reason is None:
            return "railway", "surface"
        if reason == "bridge":
            return "railway", "bridge"
    return None


@dataclass
class _Part:
    scene_id: str
    family: str
    kind: str
    nodes: list[int]
    s: np.ndarray            # cumulative metres at each node
    xy: np.ndarray           # metric coordinates of the nodes
    half_width_m: float


@dataclass
class TransportProfile:
    origin: tuple[float, float]
    deck_thickness_m: float
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    ground: np.ndarray = field(default_factory=lambda: np.zeros(0))
    target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    parts: list[_Part] = field(default_factory=list)
    surface_nodes: set[int] = field(default_factory=set)
    bridge_junctions: set[int] = field(default_factory=set)
    node_keys: dict[tuple[str, tuple[float, float]], int] = field(default_factory=dict)
    anchors: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    _by_way: dict[str, list[_Part]] = field(default_factory=dict)
    _surface_index: dict = field(default_factory=dict)

    # -- queries -----------------------------------------------------------

    def _metric(self, lon: float, lat: float) -> tuple[float, float]:
        return lonlat_to_m(lon, lat, self.origin)

    @staticmethod
    def _along(part: _Part, x: float, y: float) -> tuple[float, float]:
        """Return (distance to the part, s of the nearest point)."""
        a = part.xy[:-1]
        b = part.xy[1:]
        d = b - a
        length2 = np.maximum((d ** 2).sum(axis=1), 1e-18)
        t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / length2, 0, 1)
        px = a[:, 0] + t * d[:, 0]
        py = a[:, 1] + t * d[:, 1]
        dist = np.hypot(px - x, py - y)
        index = int(np.argmin(dist))
        s = part.s[index] + t[index] * (part.s[index + 1] - part.s[index])
        return float(dist[index]), float(s)

    def _value_on(self, part: _Part, values: np.ndarray, x: float, y: float):
        dist, s = self._along(part, x, y)
        return dist, s, float(np.interp(s, part.s, values[part.nodes]))

    def has_way(self, scene_id: str) -> bool:
        return scene_id in self._by_way

    def top_on_way(self, scene_id: str, lon: float, lat: float) -> float | None:
        """Absolute top height of a way at the point nearest (lon, lat)."""
        parts = self._by_way.get(scene_id)
        if not parts:
            return None
        x, y = self._metric(lon, lat)
        best = min(
            (self._value_on(part, self.height, x, y) for part in parts),
            key=lambda item: item[0],
        )
        return best[2]

    def centre_on_way(self, scene_id: str, lon: float, lat: float):
        """Return (distance from the nearest end in m, ground at the centre)."""
        parts = self._by_way.get(scene_id)
        if not parts:
            return None
        x, y = self._metric(lon, lat)
        best = None
        for part in parts:
            dist, s, ground = self._value_on(part, self.ground, x, y)
            if best is None or dist < best[0]:
                best = (dist, min(s, part.s[-1] - s), ground)
        return best[1], best[2]

    def is_surface_end(self, family: str, lon: float, lat: float) -> bool:
        """Whether a way end meets a way drawn on the ground."""
        index = self.node_keys.get((family, _key(lon, lat)))
        return index is not None and index in self.surface_nodes

    def is_bridge_junction(self, family: str, lon: float, lat: float) -> bool:
        """Whether two or more bridge ways meet at this point.

        Their decks overlap there with round ends; every other bridge end is
        cut square where it meets a road, lands, or leaves the patch.
        """
        index = self.node_keys.get((family, _key(lon, lat)))
        return index is not None and index in self.bridge_junctions

    def raise_at(self, family: str, lon: float, lat: float) -> float:
        """How far a ground insert is lifted at a point (0 off the ramps)."""
        index = self._surface_index.get(family)
        if index is None:
            return 0.0
        tree, parts, raise_values = index
        x, y = self._metric(lon, lat)
        from shapely.geometry import Point

        candidates = tree.query(Point(x, y).buffer(30.0))
        best = None
        for candidate in candidates:
            part = parts[int(candidate)]
            dist, _s, value = self._value_on(part, raise_values, x, y)
            if dist > part.half_width_m + 3.0:
                continue
            if best is None or dist < best[0]:
                best = (dist, value)
        return 0.0 if best is None else max(0.0, best[1])

    def raises(self, family: str) -> bool:
        return family in self._surface_index

    def raised_zone(self, family: str):
        """Lon/lat area where ``raise_at`` can be non-zero, or None."""
        index = self._surface_index.get(family)
        if index is None:
            return None
        from shapely.geometry import LineString
        from shapely.ops import transform, unary_union

        _tree, parts, _values = index
        zone = unary_union([
            LineString(part.xy).buffer(part.half_width_m + 3.0)
            for part in parts
        ])
        return transform(
            lambda x, y, z=None: _metric_to_lonlat_arrays(x, y, self.origin),
            zone,
        )


def build_transport_profile(
    features,
    bbox,
    dem_points: list[dict[str, float]],
    render_defaults: MeshSettings | None = None,
    *,
    families: tuple[str, ...] = FAMILIES,
) -> TransportProfile:
    """Solve the road and railway profiles for the ways inside the patch."""
    from shapely.geometry import LineString, MultiLineString, Point, box, shape
    from shapely.ops import transform
    from shapely.strtree import STRtree

    from .dem import _triangulated_dem_interpolator
    from .features import _railway_width_m, _road_width_m, _is_surface_water
    from .geo import _origin

    defaults = render_defaults or NEUTRAL_SETTINGS
    origin = _origin(bbox)
    deck = float(defaults.bridge_deck_thickness_m)
    clearances = {**_DEFAULT_CLEARANCE_M, **(defaults.bridge_clearance_m or {})}
    grades = {
        "road": float(defaults.bridge_road_ramp_grade),
        "railway": float(defaults.bridge_railway_ramp_grade),
    }
    tops = {
        "road": -float(defaults.road_recess_m),
        "railway": -float(defaults.railway_offset_m),
    }
    spacing = float(defaults.transport_profile_spacing_m) or feature_step_m(
        bbox, min(5.0, max(2.0, float(getattr(bbox, "dem_res_m", 10.0)) / 2.0))
    )
    profile = TransportProfile(origin=origin, deck_thickness_m=deck)
    if not dem_points:
        return profile
    ground_at = _triangulated_dem_interpolator(origin, dem_points)
    patch = box(bbox.west, bbox.south, bbox.east, bbox.north)

    def to_metric(geometry):
        return transform(lambda x, y, z=None: lonlat_to_m(x, y, origin), geometry)

    def lines_of(geometry):
        if isinstance(geometry, LineString):
            return [geometry] if not geometry.is_empty else []
        if isinstance(geometry, MultiLineString):
            return [line for line in geometry.geoms if not line.is_empty]
        return [
            line
            for part in getattr(geometry, "geoms", ())
            for line in lines_of(part)
        ]

    # -- ways ---------------------------------------------------------------
    ways = []
    for feature in features:
        kind = transport_kind(feature)
        if kind is None or kind[0] not in families:
            continue
        try:
            geometry = shape(feature.geometry)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        if geometry.geom_type not in ("LineString", "MultiLineString"):
            continue
        clipped = geometry.intersection(patch)
        lines = [line for line in lines_of(clipped) if line.length > 0]
        if not lines:
            continue
        family, way_kind = kind
        width = (
            _road_width_m(feature.tags, defaults) if family == "road"
            else _railway_width_m(feature.tags, defaults)
        )
        ways.append((feature, family, way_kind, lines, width))

    # -- crossings below bridges ------------------------------------------
    under_geometries = []
    under_info = []
    for feature in features:
        tags = feature.tags
        source = None
        kind = transport_kind(feature)
        if kind is not None and kind[1] == "surface":
            source = kind[0]
        elif feature.rule.family == "water" and _is_surface_water(tags):
            source = "water"
        elif kind is not None and kind[1] == "bridge":
            source = "bridge"
        if source is None:
            continue
        try:
            geometry = shape(feature.geometry).intersection(patch)
        except Exception as exc:
            record("transport", exc, feature, outcome=FALLBACK)
            continue
        if geometry.is_empty:
            continue
        under_geometries.append(to_metric(geometry))
        under_info.append((feature, source, kind))
    under_tree = STRtree(under_geometries) if under_geometries else None
    vertex_sets = {}

    def vertices_of(feature):
        cached = vertex_sets.get(feature.scene_id)
        if cached is None:
            try:
                geometry = shape(feature.geometry)
            except Exception as exc:
                record("transport", exc, feature, outcome=FALLBACK)
                geometry = None
            cached = set()
            for line in lines_of(geometry) if geometry is not None else []:
                cached.update(_key(*coordinate[:2]) for coordinate in line.coords)
            vertex_sets[feature.scene_id] = cached
        return cached

    def crossing_anchors(feature, family, line_ll, line_m):
        """Return [(s, source, lower_feature or None)] along a bridge part."""
        found = []
        if under_tree is None:
            return found
        own_vertices = vertices_of(feature)
        own_layer = _layer(feature.tags)
        for index in under_tree.query(line_m):
            other, source, kind = under_info[int(index)]
            if other.scene_id == feature.scene_id:
                continue
            if source == "bridge":
                if kind[0] not in FAMILIES or _layer(other.tags) >= own_layer:
                    continue
            # Ways joined at a shared node meet there; they do not cross.
            shared = [
                lonlat_to_m(lon, lat, origin)
                for lon, lat in own_vertices & vertices_of(other)
            ]
            crossing = line_m.intersection(under_geometries[int(index)])
            if crossing.is_empty:
                continue
            if crossing.geom_type in ("Point", "MultiPoint"):
                points = list(getattr(crossing, "geoms", [crossing]))
            else:
                points = [crossing.representative_point()]
            for point in points:
                if any(math.dist((point.x, point.y), v) < 0.05 for v in shared):
                    continue
                s = float(line_m.project(point))
                if s <= 1e-6 or s >= line_m.length - 1e-6:
                    continue
                if source == "bridge":
                    found.append((
                        s, "railway" if other.tags.get("railway") else "road",
                        other,
                    ))
                else:
                    found.append((s, source, None))
        return found

    # -- sampling -----------------------------------------------------------
    xy: list[tuple[float, float]] = []
    lonlat: list[tuple[float, float]] = []
    node_family: list[str] = []
    is_surface: list[bool] = []
    is_bridge: list[bool] = []
    adjacency: list[dict[int, float]] = []

    def new_node(family, lon, lat, x, y, key=None):
        if key is not None:
            existing = profile.node_keys.get((family, key))
            if existing is not None:
                return existing
        index = len(xy)
        xy.append((x, y))
        lonlat.append((lon, lat))
        node_family.append(family)
        is_surface.append(False)
        is_bridge.append(False)
        adjacency.append({})
        if key is not None:
            profile.node_keys[(family, key)] = index
        return index

    bridge_anchor_specs = []  # (node, source, lower_feature, way feature)
    for feature, family, way_kind, lines, width in ways:
        for line_ll in lines:
            line_m = to_metric(line_ll)
            coordinates = list(line_ll.coords)
            metric = list(line_m.coords)
            cumulative = [0.0]
            for first, second in zip(metric, metric[1:]):
                cumulative.append(cumulative[-1] + math.dist(first[:2], second[:2]))
            anchors = []
            if way_kind == "bridge":
                anchors = crossing_anchors(feature, family, line_ll, line_m)
                if not anchors:
                    anchors = [(line_m.length / 2.0, "default", None)]
            stations = {round(s, 6): [] for s in cumulative}
            for s, source, lower in anchors:
                stations.setdefault(round(s, 6), []).append((source, lower))
            total = cumulative[-1]
            count = max(1, int(math.ceil(total / spacing)))
            for step in range(1, count):
                stations.setdefault(round(total * step / count, 6), [])
            nodes = []
            s_values = []
            node_xy = []
            vertex_at = {round(s, 6): index for index, s in enumerate(cumulative)}
            for s in sorted(stations):
                if s in vertex_at:
                    lon, lat = coordinates[vertex_at[s]][:2]
                    x, y = metric[vertex_at[s]][:2]
                    node = new_node(family, lon, lat, x, y, _key(lon, lat))
                else:
                    point = line_m.interpolate(s)
                    lon, lat = _metric_to_lonlat(point.x, point.y, origin)
                    node = new_node(family, lon, lat, point.x, point.y)
                if way_kind == "surface":
                    is_surface[node] = True
                else:
                    is_bridge[node] = True
                if nodes and node != nodes[-1]:
                    distance = max(1e-6, s - s_values[-1])
                    adjacency[node][nodes[-1]] = distance
                    adjacency[nodes[-1]][node] = distance
                if nodes and node == nodes[-1]:
                    continue
                nodes.append(node)
                s_values.append(s)
                node_xy.append((xy[node][0], xy[node][1]))
                for source, lower in stations[s]:
                    bridge_anchor_specs.append((node, source, lower, feature))
            if len(nodes) < 2:
                continue
            part = _Part(
                scene_id=feature.scene_id, family=family, kind=way_kind,
                nodes=nodes, s=np.asarray(s_values), xy=np.asarray(node_xy),
                half_width_m=width / 2.0,
            )
            profile.parts.append(part)
            profile._by_way.setdefault(feature.scene_id, []).append(part)

    n = len(xy)
    if n == 0:
        return profile
    # A bridge end that nothing else joins lands on the ground, unless the
    # patch edge cut it: there the deck runs on level.
    edge = patch.boundary
    bridge_parts_at: dict[int, int] = {}
    for part in profile.parts:
        if part.kind != "bridge":
            continue
        for node in (part.nodes[0], part.nodes[-1]):
            bridge_parts_at[node] = bridge_parts_at.get(node, 0) + 1
            if len(adjacency[node]) == 1 and not is_surface[node]:
                lon, lat = lonlat[node]
                if edge.distance(Point(lon, lat)) > 1e-9:
                    is_surface[node] = True
    profile.bridge_junctions = {
        node for node, count in bridge_parts_at.items() if count > 1
    }
    profile.xy = np.asarray(xy)
    ground = np.asarray([ground_at(lon, lat) for lon, lat in lonlat])
    target = ground + np.asarray([tops[family] for family in node_family])
    surface = np.asarray(is_surface)
    profile.ground = ground
    profile.target = target
    profile.surface_nodes = set(np.nonzero(surface)[0].tolist())
    grade = np.asarray([grades[family] for family in node_family])

    # -- solve --------------------------------------------------------------
    anchor_value = {}

    def anchor_requirements(height):
        required = {}
        records = []
        for node, source, lower, _feature in bridge_anchor_specs:
            if source == "default":
                base = ground[node]
                clearance = clearances["default"]
            elif lower is not None:
                if height is None or not profile.has_way(lower.scene_id):
                    continue
                lon, lat = lonlat[node]
                base = profile.top_on_way(lower.scene_id, lon, lat)
                clearance = clearances.get(source or "road", clearances["road"])
            else:
                base = ground[node]
                clearance = clearances[source]
            value = base + clearance + deck
            required[node] = max(required.get(node, -math.inf), value)
            records.append((node, source, base, clearance))
        return required, records

    height = None
    records = []
    for _pass in range(4):
        required, records = anchor_requirements(height)
        if height is not None and all(
            abs(required.get(node, 0.0) - anchor_value.get(node, 0.0)) < 1e-4
            for node in set(required) | set(anchor_value)
        ):
            break
        anchor_value = required
        height = _solve(
            n, adjacency, target, surface, grade, anchor_value,
        )
        profile.height = height

    profile.height = height
    profile.anchors = [
        {
            "node": node,
            "lonlat": lonlat[node],
            "source": source,
            "required_m": clearance,
            "achieved_m": float(height[node] - deck - base),
        }
        for node, source, base, clearance in records
    ]

    # -- ramps onto the ground ----------------------------------------------
    raise_values = np.where(surface, np.maximum(height - target, 0.0), 0.0)
    for family in families:
        family_parts = [
            part for part in profile.parts
            if part.family == family and part.kind == "surface"
            and float(raise_values[part.nodes].max()) > 1e-6
        ]
        if family_parts:
            profile._surface_index[family] = (
                STRtree([LineString(part.xy) for part in family_parts]),
                family_parts,
                raise_values,
            )

    # -- report -------------------------------------------------------------
    steepest = 0.0
    largest_step = 0.0
    for node in range(n):
        for other, distance in adjacency[node].items():
            if other < node:
                continue
            if surface[node] and surface[other] and raise_values[node] <= 1e-6 \
                    and raise_values[other] <= 1e-6:
                continue  # plain ground roads follow the terrain
            rise = abs(float(height[node] - height[other]))
            steepest = max(steepest, rise / distance)
            largest_step = max(largest_step, rise)
    raised_length = 0.0
    for part in profile.parts:
        if part.kind != "surface":
            continue
        values = raise_values[part.nodes]
        for index in range(len(part.nodes) - 1):
            if max(values[index], values[index + 1]) > 0.05:
                raised_length += float(part.s[index + 1] - part.s[index])
    profile.stats = {
        "ways": len({part.scene_id for part in profile.parts}),
        "bridge_ways": len({
            part.scene_id for part in profile.parts if part.kind == "bridge"
        }),
        "samples": n,
        "sample_spacing_m": round(spacing, 3),
        "anchors": len(profile.anchors),
        "ramp_grades_pct": {k: round(v * 100.0, 3) for k, v in grades.items()},
        "max_grade_pct": round(steepest * 100.0, 3),
        "max_step_between_samples_m": round(largest_step, 3),
        "raised_approach_length_m": round(raised_length, 1),
        "max_approach_raise_m": round(float(raise_values.max(initial=0.0)), 3),
    }
    return profile


def _metric_to_lonlat_arrays(x, y, origin):
    from .geo import EARTH_RADIUS_M

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lon = origin[0] + np.degrees(
        x / (EARTH_RADIUS_M * math.cos(math.radians(origin[1])))
    )
    lat = origin[1] + np.degrees(y / EARTH_RADIUS_M)
    return lon, lat


def _metric_to_lonlat(x: float, y: float, origin) -> tuple[float, float]:
    from .geo import EARTH_RADIUS_M

    lon = origin[0] + math.degrees(
        x / (EARTH_RADIUS_M * math.cos(math.radians(origin[1])))
    )
    lat = origin[1] + math.degrees(y / EARTH_RADIUS_M)
    return lon, lat


def _solve(n, adjacency, target, surface, grade, anchors) -> np.ndarray:
    """Grade-limited ramps from the anchors, then taut bridges."""
    # Envelope: the lowest a sample may be so that every anchor can be
    # reached at the ramp grade. It stops spreading over ground samples
    # already above it.
    envelope = np.full(n, -np.inf)
    heap = []
    for node, value in anchors.items():
        envelope[node] = max(envelope[node], value)
        heapq.heappush(heap, (-envelope[node], node))
    while heap:
        negative, node = heapq.heappop(heap)
        value = -negative
        if value < envelope[node] - 1e-12:
            continue
        if surface[node] and value <= target[node]:
            continue
        for other, distance in adjacency[node].items():
            candidate = value - grade[other] * distance
            if candidate > envelope[other] + 1e-9:
                envelope[other] = candidate
                heapq.heappush(heap, (-candidate, other))

    height = np.where(surface, np.maximum(target, envelope), np.nan)
    floor = np.maximum(target, envelope)  # bridge samples never drop below

    free = [node for node in range(n) if not surface[node]]
    if not free:
        return height
    free_set = set(free)
    # Key samples: anchors, junctions, free ends, and samples next to fixed
    # ground samples. Between keys a bridge runs straight.
    keys = {
        node for node in free
        if node in anchors or len(adjacency[node]) != 2
        or any(other not in free_set for other in adjacency[node])
    }
    key_height: dict[int, float] = {}
    for _refine in range(50):
        chains = _chains(keys, free_set, adjacency)
        key_list = sorted(keys)
        for node in key_list:
            if node not in key_height:
                value = height[node]
                key_height[node] = floor[node] if not np.isfinite(value) else value
        links: dict[int, list[tuple[int | None, float, float]]] = {
            node: [] for node in key_list
        }
        for start, end, path, length in chains:
            if end is None:
                continue
            links[start].append((end, length, 0.0))
            if end in links:
                links[end].append((start, length, 0.0))
        for node in key_list:
            for other, distance in adjacency[node].items():
                if other not in free_set:
                    links[node].append((other, distance, 1.0))
        for _iteration in range(4000):
            change = 0.0
            for node in key_list:
                weights = 0.0
                total = 0.0
                for other, length, fixed in links[node]:
                    value = height[other] if fixed else key_height.get(other)
                    if value is None or not np.isfinite(value):
                        continue
                    weights += 1.0 / length
                    total += value / length
                new = floor[node] if weights == 0 else max(floor[node], total / weights)
                change = max(change, abs(new - key_height[node]))
                key_height[node] = new
            if change < 1e-5:
                break
        for node, value in key_height.items():
            height[node] = value
        promoted = False
        for start, end, path, length in chains:
            if not path:
                continue
            a = key_height[start]
            b = key_height[end] if end is not None else a
            distance = 0.0
            previous = start
            worst = (0.0, None)
            for node in path:
                distance += adjacency[previous][node]
                previous = node
                fraction = distance / length if length > 0 else 0.0
                value = a + fraction * (b - a)
                gap = floor[node] - value
                if gap > worst[0]:
                    worst = (gap, node)
                height[node] = max(value, floor[node])
            if worst[1] is not None and worst[0] > 0.05:
                keys.add(worst[1])
                promoted = True
        if not promoted:
            break
    return height


def _chains(keys, free_set, adjacency):
    """Return chains (start key, end key or fixed node, interior, length)."""
    chains = []
    seen_edges = set()
    for start in keys:
        for first, distance in adjacency[start].items():
            if first not in free_set or (start, first) in seen_edges:
                continue
            path = []
            length = distance
            previous, current = start, first
            seen_edges.add((start, first))
            while current not in keys:
                path.append(current)
                nexts = [
                    (other, d) for other, d in adjacency[current].items()
                    if other != previous
                ]
                if not nexts:
                    break
                other, d = nexts[0]
                if other not in free_set:
                    break
                length += d
                previous, current = current, other
            seen_edges.add((current, previous))
            # Samples next to fixed ground samples are keys, so a chain only
            # stops off a key on a closed loop without one.
            end = current if current in keys else None
            chains.append((start, end, path, length))
    return chains
