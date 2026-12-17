"""Fetch OSM data from the downloaded regions and normalise it."""
from __future__ import annotations

import logging
import math
import time
from typing import Any

from ..cache import TTLCache
from ..config import settings
from .geo import BBoxMetrics, polygon_simplify_tolerance
from ..render_profiles import LANDCOVER_CLASSES
from .landcover import landcover_class
from .osm_store import Rule, rule
from .scene import (
    SceneFeature,
    barrier_type,
    is_building,
    is_building_part,
    is_pin_landmark,
    build_vertical_relation_graph,
    semantic_properties,
    semantic_rule,
)
from .geometry_errors import FALLBACK, record

logger = logging.getLogger(__name__)

# Bump the count version when the query rules or the store change, the
# semantic version whenever normalisation or classification changes. Both keys
# carry the regions' fingerprint.
_COUNT_OSM_CACHE_VERSION = "v6"
_SEMANTIC_OSM_CACHE_VERSION = "v26"

_ROAD_HIGHWAY_TYPES = (
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "service",
    "living_street",
    "road",
    "cycleway",
    "path",
    "footway",
    "pedestrian",
    "steps",
    "track",
    "raceway",
    "busway",
    "bus_guideway",
    "escape",
)

_RAILWAY_TYPES = (
    "rail",
    "light_rail",
    "narrow_gauge",
    "tram",
    "subway",
    "monorail",
    "funicular",
    "construction",
    "disused",
    "abandoned",
    "razed",
    "platform",
)

_STRUCTURE_TYPES = (
    "bridge",
    "tower",
    "water_tower",
    "storage_tank",
    "silo",
    "gasometer",
    "chimney",
    "mast",
    "communications_tower",
    "lighthouse",
    "pier",
    "breakwater",
    "jetty",
    "groyne",
    "dyke",
    "embankment",
)


class _NormalisedFeatures(list):
    """Feature list carrying diagnostics until it is wrapped as GeoJSON."""

    def __init__(self, features: list[dict[str, Any]], diagnostics: dict[str, Any]):
        super().__init__(features)
        self.diagnostics = diagnostics


def _own_building(tags: dict[str, Any], relation_tags: list[dict[str, Any]]) -> bool:
    """A multipolygon member way that is a building (part) of its own.

    Detailed models reuse one way as a ring of a part and as a part itself:
    a tower's outline is the outer ring of its crown, the core of a belfry
    the hole of the ring above it. Its tags are then not a copy of the
    relation's, as on old-style multipolygons whose outer way repeats them.
    """
    if not (is_building(tags) or is_building_part(tags)):
        return False
    return not any(
        all(relation.get(key) == value for key, value in tags.items())
        for relation in relation_tags
    )


class OSMSourceUnavailable(RuntimeError):
    """Raised when no downloaded region can serve a query."""
    def __init__(self, detail: str = "no OSM data here"):
        self.detail = detail
        super().__init__(detail)


NO_REGION = ("no downloaded region covers this patch. Add one on the "
             "Regions page.")


class OSMSource:
    """OSM features from the stores of the downloaded regions.

    ``regions`` is the ``RegionManager`` (anything with ``stores_for``,
    ``coverage_of`` and ``fingerprint``); without it every query fails.
    """

    def __init__(self, cache: TTLCache, regions: Any = None):
        self.cache = cache
        self.regions = regions

    def _fingerprint(self) -> str:
        return self.regions.fingerprint() if self.regions is not None else ""

    def _stores(self, rules: dict[str, list[Rule]]):
        if self.regions is None:
            raise OSMSourceUnavailable(NO_REGION)
        boxes = [r.bbox for group in rules.values() for r in group]
        if not boxes:
            return []
        union = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes))
        stores = self.regions.stores_for(union)
        if not stores:
            raise OSMSourceUnavailable(NO_REGION)
        return stores

    # ── Public API ──────────────────────────────────────────────────
    def query(
        self,
        bbox: BBoxMetrics,
        want: tuple[str, ...] = (
            "buildings", "roads", "water", "landuse", "railways", "structures",
        ),
        road_types: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Features of the ``want`` families; ``road_types`` limits the
        highway values fetched (all of them when None)."""
        want = self._with_road_types(want, road_types)
        cache_key = self._semantic_cache_key(bbox, want)
        cached = self.cache.get(cache_key)
        if cached is not None:
            logger.info("osm cache hit: %s", cache_key)
            return cached

        queried = self._query_source(bbox, want)
        normalization = getattr(queried, "diagnostics", None)
        features = list(queried)

        tol = polygon_simplify_tolerance(bbox.lod)
        if tol is not None:
            # These features are exported as solid surfaces. Their geometries
            # are longitude/latitude degrees, while ``tol`` is in metres, so
            # applying it directly would destroy small parking and road areas.
            features = [
                f if _is_printable_surface(f) else self._simplify(f, tol)
                for f in features
            ]

        if normalization is None:
            normalization = {
                "queried_elements": None,
                "normalized_features": len(features),
                "dropped_elements": None,
                "dropped_by_reason": {},
            }
        families: dict[str, int] = {}
        for feature in features:
            family = semantic_rule(
                feature.get("properties", {}).get("tags", {}) or {}
            ).family
            families[family] = families.get(family, 0) + 1
        # Hand-written GeoJSON may lack OSM identity; without it a feature
        # cannot be a stable graph node, so it is left out of this stage.
        graph_features = [
            feature for feature in features
            if "osm_type" in (feature.get("properties", {}) or {})
            and "osm_id" in (feature.get("properties", {}) or {})
        ]
        vertical_graph = build_vertical_relation_graph(graph_features)
        coverage = (self.regions.coverage_of((bbox.west, bbox.south, bbox.east, bbox.north))
                    if self.regions is not None else None)
        collection = {
            "type": "FeatureCollection",
            "features": features,
            "diagnostics": {
                "coverage": coverage,
                "normalization": normalization,
                "families": families,
                "vertical_relations": vertical_graph.to_dict(),
            },
        }
        self.cache.put(cache_key, collection, settings.cache_ttl_osm_s)
        return collection

    def count(
        self,
        bbox: BBoxMetrics,
        want: tuple[str, ...],
        road_types: frozenset[str] | None = None,
    ) -> dict[str, int]:
        """Number of OSM elements per family, without their geometry.

        Much cheaper than ``query`` (about 2 s a family on 100 x 100 km), so
        the build cost can be estimated before anything is downloaded.
        """
        want = self._with_road_types(want, road_types)
        rules = self._query_rules(bbox, want)
        if not rules:
            return {}
        key = (f"osm:count:{_COUNT_OSM_CACHE_VERSION}:{self._fingerprint()}:"
               f"{bbox.west:.5f}:{bbox.south:.5f}:{bbox.east:.5f}:{bbox.north:.5f}:"
               f"{','.join(sorted(want))}")
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        counts: dict[str, int] = {family: 0 for family in rules}
        for _region, store in self._stores(rules):
            for family, n in store.count(rules).items():
                counts[family] += n
        self.cache.put(key, counts, settings.cache_ttl_osm_s)
        return counts

    @staticmethod
    def _with_road_types(want: tuple[str, ...], road_types: frozenset[str] | None) -> tuple[str, ...]:
        """Carry a road-type filter in ``want`` (so in the cache keys) as
        ``roads=type|type``; no filter, or every type, is plain ``roads``."""
        if "roads" not in want or road_types is None or set(_ROAD_HIGHWAY_TYPES) <= road_types:
            return want
        kept = "|".join(t for t in _ROAD_HIGHWAY_TYPES if t in road_types)
        return tuple(f"roads={kept}" if w == "roads" else w for w in want)

    def _semantic_cache_key(self, bbox: BBoxMetrics, want: tuple[str, ...]) -> str:
        """Return the cache key for LOD-specific semantic GeoJSON output."""
        return (
            f"osm:semantic:{_SEMANTIC_OSM_CACHE_VERSION}:{self._fingerprint()}:{bbox.lod}:"
            f"{bbox.west:.5f}:{bbox.south:.5f}:{bbox.east:.5f}:{bbox.north:.5f}:"
            f"{','.join(sorted(want))}"
        )

    # ── Sources ────────────────────────────────────────────────────
    @staticmethod
    def _query_rules(bbox: BBoxMetrics | None, want: tuple[str, ...]) -> dict[str, list[Rule]]:
        """Filters per family (water also serves land cover). With no
        ``bbox`` they are the import rules: what a region's store keeps."""
        box = None if bbox is None else (bbox.west, bbox.south, bbox.east, bbox.north)
        groups: dict[str, list[Rule]] = {}

        def add(family: str, types: str, key: str, values=None, exclude=None,
                at=box) -> None:
            groups.setdefault(family, []).append(rule(types, key, values, exclude, at))

        if "buildings" in want:
            add("buildings", "nwr", "building")
            add("buildings", "nwr", "building:part")
            add("buildings", "relation", "type", ("building",))
        roads = next((w for w in want if w == "roads" or w.startswith("roads=")), None)
        if roads is not None:
            types = _ROAD_HIGHWAY_TYPES if roads == "roads" else roads.split("=", 1)[1].split("|")
            types = tuple(t for t in types if t)
            if types:
                add("roads", "nwr", "highway", types)
            add("roads", "nwr", "amenity", ("parking",))
            # Aviation movement areas are transport surfaces too. Keep every
            # value so normalization retains the original OSM data; the scene
            # classifier decides which values have a printable footprint.
            add("roads", "nwr", "aeroway")
        if "landuse" in want:
            add("landuse", "nwr", "landuse")
            # Land cover mapped outside landuse=* (the LANDCOVER_CLASSES table).
            for key in ("natural", "leisure", "amenity"):
                add("landuse", "wr", key, sorted(
                    name for name, tag, _label, _material in LANDCOVER_CLASSES if tag == key))
        # "water" is all of it; "lakes", "rivers" and "coast" are its parts,
        # for profiles that leave some out (15 000 streams on 100 km a relief
        # print would not use). Land cover needs the water areas and the
        # coast it borders, not the waterway lines.
        everything = "water" in want
        areas = everything or "landuse" in want
        if areas or "lakes" in want or "rivers" in want or "major_rivers" in want:
            add("water", "nwr", "natural", ("water",))
            add("water", "nwr", "water")
        if everything or "rivers" in want:
            add("water", "nwr", "waterway")
        elif "major_rivers" in want:
            # Small scales leave out streams, ditches and drains (most of the
            # waterways on a large area).
            add("water", "nwr", "waterway", exclude=("stream", "ditch", "drain"))
        if areas or "coast" in want:
            # Coastlines are directed ways (land on the left, sea on the
            # right), not water polygons. Search slightly beyond the selected
            # patch so an all-sea or all-land crop near the shore can still be
            # classified from its nearest coastline
            # (at most 20 km: a large patch nearly always holds its own coast).
            coast_box = None
            if bbox is not None:
                s_, w_, n_, e_ = bbox.south, bbox.west, bbox.north, bbox.east
                padding_m = min(20_000.0, max(5_000.0, bbox.diagonal_m))
                pad_lat = padding_m / 111_320.0
                pad_lon = padding_m / (
                    111_320.0 * max(0.01, math.cos(math.radians((s_ + n_) / 2.0)))
                )
                coast_box = (w_ - pad_lon, s_ - pad_lat, e_ + pad_lon, n_ + pad_lat)
            add("water", "way", "natural", ("coastline",), at=coast_box)
        if "railways" in want:
            add("railways", "nwr", "railway", _RAILWAY_TYPES)
            add("railways", "nwr", "disused:railway")
            add("railways", "nwr", "abandoned:railway")
            add("railways", "nwr", "construction:railway")
            add("railways", "nwr", "public_transport", ("platform",))
        if "structures" in want:
            add("structures", "nwr", "man_made", _STRUCTURE_TYPES + ("bridge_pier",))
            add("structures", "nwr", "bridge:support")
            # Optional profile policies can symbolise fences and hedges.
            add("structures", "nwr", "barrier",
                ("wall", "retaining_wall", "city_wall", "fence", "hedge"))
            add("structures", "nwr", "amenity", ("shelter",))
            # Landmarks drawn as buildings, and city walls mapped only as
            # historic (drawn as walls).
            add("structures", "wr", "historic", ("monument", "citywalls"))
            # Terrain breaklines (embankments are in the structure pattern).
            add("structures", "way", "natural", ("cliff",))
        if "places" in want:
            # Only for the place search: no profile draws them.
            from .osm_store import _PLACE_RANKS

            add("places", "nwr", "place", sorted(_PLACE_RANKS))
            add("places", "node", "natural", ("peak", "volcano"))
        return groups

    def _query_source(self, bbox: BBoxMetrics, want: tuple[str, ...]) -> list[dict[str, Any]]:
        # Not cached: the local stores answer in a fraction of the time the
        # semantic stage (cached in ``query``) takes.
        rules = self._query_rules(bbox, want)
        if not rules:
            return []
        start = time.time()
        # Neighbouring extracts overlap along their borders: keep one copy.
        merged: dict[tuple[str, int], dict[str, Any]] = {}
        for region, store in self._stores(rules):
            try:
                found = store.query(rules)
            except Exception as exc:
                raise OSMSourceUnavailable(
                    f"the OSM data of region {region} cannot be read: {exc}") from exc
            for element in found:
                merged.setdefault((element["type"], element["id"]), element)
        order = {"node": 0, "way": 1, "relation": 2}
        elements = sorted(merged.values(), key=lambda e: (order[e["type"]], e["id"]))
        logger.info("osm query took %.1fs, %d elements", time.time() - start, len(elements))
        diagnostics: dict[str, Any] = {}
        features = self._normalise_elements(elements, diagnostics=diagnostics)
        return _NormalisedFeatures(features, diagnostics)

    # ── Helpers ────────────────────────────────────────────────────
    @staticmethod
    def _normalise_elements(
        elements: list[dict[str, Any]],
        diagnostics: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        dropped: dict[str, int] = {}

        def drop(reason: str) -> None:
            dropped[reason] = dropped.get(reason, 0) + 1

        relation_geometries: dict[int, dict[str, Any]] = {}
        # Member way -> tags of the multipolygons it belongs to.
        multipolygon_member_ways: dict[int, list[dict[str, Any]]] = {}
        building_relations_by_way: dict[int, list[int]] = {}
        for element in elements:
            if element.get("type") != "relation":
                continue
            tags = element.get("tags") or {}
            if (
                tags.get("type") == "building"
                and element.get("id") is not None
            ):
                for member in element.get("members", []):
                    if (
                        member.get("type") == "way"
                        and member.get("ref") is not None
                    ):
                        building_relations_by_way.setdefault(
                            member["ref"], []
                        ).append(element["id"])
            relation_geometry = _multipolygon_geometry(element)
            if relation_geometry is None:
                continue
            relation_id = element.get("id")
            if relation_id is not None:
                relation_geometries[relation_id] = relation_geometry
            for member in element.get("members", []):
                if member.get("type") == "way" and member.get("ref") is not None:
                    multipolygon_member_ways.setdefault(member["ref"], []).append(tags)

        for e in elements:
            if (
                e.get("type") == "node"
                and not (e.get("tags") or {}).get("bridge:support")
                and (e.get("tags") or {}).get("man_made") != "bridge_pier"
                and not is_pin_landmark(e.get("tags") or {})
            ):
                drop("zero_area_node")
                continue  # skip zero-area nodes
            if e.get("type") == "relation":
                relation_geometry = relation_geometries.get(e.get("id"))
                if relation_geometry is None:
                    reason = (
                        "relation_metadata_only"
                        if (e.get("tags") or {}).get("type") == "building"
                        else "relation_assembly_failed"
                    )
                    drop(reason)
                    continue
                tags = e.get("tags") or {}
                out.append({
                    "type": "Feature",
                    "properties": {
                        "osm_id": e.get("id"),
                        "osm_type": "relation",
                        "tags": tags,
                        **semantic_properties(tags),
                        "relation_members": [
                            {
                                key: member.get(key)
                                for key in ("type", "ref", "role")
                                if member.get(key) is not None
                            }
                            for member in e.get("members", [])
                        ],
                    },
                    "geometry": relation_geometry,
                })
                continue
            if (
                e.get("type") == "way"
                and e.get("id") in multipolygon_member_ways
                # A river mouth closes the coastline with a way that is also
                # the river area's outer ring: without it the coast has a gap
                # and no sea is found.
                and (e.get("tags") or {}).get("natural") != "coastline"
                and not _own_building(
                    e.get("tags") or {}, multipolygon_member_ways[e["id"]])
            ):
                drop("multipolygon_member_way")
                continue
            geom = e.get("geometry") or {}
            tags = e.get("tags") or {}
            if e.get("type") == "node" and "lon" in e and "lat" in e:
                coords = [e["lon"], e["lat"]]
            elif isinstance(geom, list):
                # Overpass `out geom` returns way nodes, not GeoJSON points.
                coords = [
                    [node["lon"], node["lat"]]
                    for node in geom
                    if isinstance(node, dict)
                    and "lon" in node and "lat" in node
                ]
            elif isinstance(geom, dict):
                coords = geom.get("coordinates")
            else:
                coords = None

            if not coords:
                drop("missing_geometry")
                continue
            if isinstance(geom, dict) and e.get("type") == "way":
                # Preserve GeoJSON's Polygon coordinates as one outer ring.
                # GeoJSON-like test fixtures provide [[[lon, lat], ...]].
                if (
                    isinstance(coords, list)
                    and len(coords) == 1
                    and isinstance(coords[0], list)
                    and coords[0]
                    and isinstance(coords[0][0], list)
                ):
                    ring = coords[0]
                    if ring[0] == ring[-1]:
                        coords = ring
            is_closed = len(coords) >= 4 and coords[0] == coords[-1]
            if e.get("type") == "node":
                kind = "Point"
            elif tags.get("natural") == "coastline":
                # Direction is semantically important: OSM requires land on
                # the left and sea on the right of every coastline way.
                kind = "LineString"
            elif (
                tags.get("highway")
                or tags.get("aeroway")
                or tags.get("waterway")
                or tags.get("railway")
                or barrier_type(tags)
                or tags.get("man_made")
                or tags.get("natural") == "cliff"
            ) and not is_closed:
                kind = "LineString"
            elif e.get("type") == "way" and is_closed:
                kind = "Polygon"
                if isinstance(geom, list):
                    coords = [coords]
                elif isinstance(geom, dict) and coords and isinstance(coords[0], list):
                    coords = [coords]
            else:
                drop("unsupported_geometry")
                continue
            if not coords:
                drop("empty_geometry")
                continue

            properties = {
                "osm_id": e.get("id"),
                "osm_type": e.get("type"),
                "tags": tags,
                **semantic_properties(tags),
            }
            relation_ids = building_relations_by_way.get(e.get("id"), [])
            if relation_ids:
                properties["building_relation_ids"] = sorted(set(relation_ids))
            properties = {
                k: v for k, v in properties.items() if v is not None
            }

            out.append(
                {
                    "type": "Feature",
                    "properties": properties,
                    "geometry": {"type": kind, "coordinates": coords},
                }
            )
        if diagnostics is not None:
            diagnostics.update({
                "queried_elements": len(elements),
                "normalized_features": len(out),
                "dropped_elements": len(elements) - len(out),
                "dropped_by_reason": dropped,
            })
        # Make the semantic boundary real inside ingestion, while preserving
        # the GeoJSON contract consumed by the API and mesh generator.
        return [SceneFeature.from_geojson(feature).to_geojson() for feature in out]

    @staticmethod
    def _simplify(feature: dict[str, Any], tol_m: float) -> dict[str, Any]:
        """Simplify a Feature's polygon geometry by ``tol_m`` metres."""
        from shapely.geometry import shape  # type: ignore

        try:
            geom = shape(feature["geometry"])
            if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
                return feature
            simplified = geom.simplify(tol_m, preserve_topology=True)
            if simplified.is_empty:
                return feature
            from shapely.geometry import mapping  # type: ignore
            return {**feature, "geometry": mapping(simplified)}
        except Exception as exc:
            record("osm", exc, feature, outcome=FALLBACK)
            return feature


def _is_printable_surface(feature: dict[str, Any]) -> bool:
    """Return whether a feature's exact geometry is required for export."""
    tags = feature.get("properties", {}).get("tags", {}) or {}
    return bool(
        is_building(tags)
        or is_building_part(tags)
        or tags.get("highway")
        or tags.get("aeroway")
        or tags.get("railway")
        or tags.get("amenity") == "parking"
        or tags.get("natural") in ("water", "coastline")
        or tags.get("water")
        or tags.get("waterway")
        or tags.get("landuse") == "reservoir"
        or tags.get("man_made")
        or tags.get("bridge:support")
        or barrier_type(tags)
        or tags.get("historic") == "monument"
        or landcover_class(tags) is not None
    )


def _multipolygon_geometry(element: dict[str, Any]) -> dict[str, Any] | None:
    """Assemble an Overpass `out geom` multipolygon relation, including holes."""
    tags = element.get("tags") or {}
    if tags.get("type") != "multipolygon":
        return None
    from shapely.geometry import LineString, mapping
    from shapely.ops import polygonize, unary_union

    by_role: dict[str, list[Any]] = {"outer": [], "inner": []}
    for member in element.get("members", []):
        if member.get("type") != "way":
            continue
        role = member.get("role") or "outer"
        if role not in by_role:
            continue
        coordinates = [
            (point["lon"], point["lat"])
            for point in member.get("geometry", [])
            if isinstance(point, dict) and "lon" in point and "lat" in point
        ]
        if len(coordinates) >= 2:
            by_role[role].append(LineString(coordinates))

    if not by_role["outer"]:
        return None
    try:
        outers = list(polygonize(unary_union(by_role["outer"])))
        if not outers:
            return None
        geometry = unary_union(outers)
        if by_role["inner"]:
            inners = list(polygonize(unary_union(by_role["inner"])))
            if inners:
                geometry = geometry.difference(unary_union(inners))
        if not geometry.is_valid:
            geometry = geometry.buffer(0)
        if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon"):
            return None
        return mapping(geometry)
    except Exception as exc:
        record("osm", exc, element)
        return None
