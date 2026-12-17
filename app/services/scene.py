"""Central, data-driven OSM semantic classification.

This module deliberately resolves *meaning*, not mesh geometry.  Keeping this
step independent from :mod:`mesh` gives later scene/vertical-graph work a
stable input and makes unsupported objects observable instead of accidental
geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .geometry_errors import FALLBACK, record
from ..render_profiles import LANDCOVER_CLASSES


@dataclass(frozen=True)
class VerticalRelation:
    """A directed, explainable ordering or connectivity constraint."""

    source_id: str
    target_id: str
    relation: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation": self.relation,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerticalRelationGraph:
    """Stable graph output used before metric elevation is resolved.

    ``above`` and ``below`` are deliberately ordering constraints, never a
    conversion from OSM's ``layer`` tag into a Z value.  Conflicts remain in
    the graph so callers can report them instead of silently choosing a mesh.
    """

    node_ids: tuple[str, ...]
    relations: tuple[VerticalRelation, ...]
    conflicts: tuple[VerticalRelation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": len(self.node_ids),
            "relations": [relation.to_dict() for relation in self.relations],
            "conflicts": [relation.to_dict() for relation in self.conflicts],
        }

    def validate(self) -> "VerticalRelationGraph":
        """Return this graph with contradictory ordering constraints reported.

        Connectivity is intentionally excluded from cycle detection: a cycle of
        ``connects`` edges is an ordinary road network, whereas a cycle of
        strict above/below constraints is physically impossible.
        """
        ordering: dict[str, set[str]] = {node_id: set() for node_id in self.node_ids}
        conflicts = {(item.source_id, item.target_id, item.relation, item.reason)
                     for item in self.conflicts}
        for relation in self.relations:
            if relation.relation == "above":
                ordering.setdefault(relation.source_id, set()).add(relation.target_id)
            elif relation.relation == "below":
                ordering.setdefault(relation.target_id, set()).add(relation.source_id)

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str, trail: tuple[str, ...]) -> None:
            if node_id in visiting:
                start = trail.index(node_id)
                cycle = trail[start:] + (node_id,)
                conflicts.add((cycle[0], cycle[-2], "conflicts", "vertical_order_cycle"))
                return
            if node_id in visited:
                return
            visiting.add(node_id)
            for target_id in sorted(ordering.get(node_id, ())):
                visit(target_id, trail + (target_id,))
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in sorted(ordering):
            visit(node_id, (node_id,))
        return VerticalRelationGraph(
            node_ids=self.node_ids,
            relations=self.relations,
            conflicts=tuple(VerticalRelation(*item) for item in sorted(conflicts)),
        )


@dataclass(frozen=True)
class SemanticRule:
    """The rendering-relevant interpretation of one OSM feature class."""

    family: str
    scene_type: str
    geometry_policy: str
    vertical_policy: str


@dataclass(frozen=True)
class FeatureDecision:
    """A stable, machine-readable rendering decision for one scene feature."""

    status: str
    reason: str
    stage: str = "profile"

    def to_dict(self) -> dict[str, str]:
        return {"status": self.status, "reason": self.reason, "stage": self.stage}


@dataclass(frozen=True)
class ResolvedMeasurement:
    """A metric value together with the source used to resolve it."""

    name: str
    value: float
    unit: str
    source: str
    confidence: str = "resolved"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "source": self.source,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class SceneFeature:
    """A normalized OSM object with an explicit semantic contract.

    GeoJSON remains the public/API format.  This value object is the internal
    boundary that the future overlap resolver and vertical-relation graph will
    consume, so those stages no longer need to rediscover meaning from tags.
    """

    scene_id: str
    osm_type: str
    osm_id: int | str
    tags: dict[str, Any]
    geometry: dict[str, Any]
    rule: SemanticRule
    relation_members: tuple[dict[str, Any], ...] = ()
    building_relation_ids: tuple[int, ...] = ()
    decisions: tuple[FeatureDecision, ...] = ()
    measurements: tuple[ResolvedMeasurement, ...] = ()
    # Every normalized/API property, for the GeoJSON view the geometry code
    # reads alongside the typed fields.
    source_properties: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_geojson(
        cls,
        feature: dict[str, Any],
        *,
        fallback_id: str | None = None,
    ) -> "SceneFeature":
        properties = feature.get("properties", {}) or {}
        if "osm_type" in properties and "osm_id" in properties:
            osm_type = str(properties["osm_type"])
            osm_id = properties["osm_id"]
            scene_id = f"{osm_type}/{osm_id}"
        elif fallback_id is not None:
            # Hand-written GeoJSON without OSM provenance gets a deterministic
            # scene-local identity.
            osm_type = "feature"
            osm_id = fallback_id
            scene_id = f"feature/{fallback_id}"
        else:
            raise KeyError("scene features require osm_type and osm_id")
        tags = dict(properties.get("tags", {}) or {})
        return cls(
            scene_id=scene_id,
            osm_type=osm_type,
            osm_id=osm_id,
            tags=tags,
            geometry=dict(feature["geometry"]),
            rule=semantic_rule(tags),
            relation_members=tuple(
                dict(member) for member in properties.get("relation_members", [])
            ),
            building_relation_ids=tuple(
                int(value) for value in properties.get("building_relation_ids", [])
            ),
            source_properties=dict(properties),
        )

    def to_geojson(self) -> dict[str, Any]:
        """Serialize the typed scene boundary without exposing Python types."""
        properties: dict[str, Any] = {
            **self.source_properties,
            "scene_id": self.scene_id,
            "osm_id": self.osm_id,
            "osm_type": self.osm_type,
            "tags": dict(self.tags),
            **semantic_properties(self.tags),
        }
        if self.relation_members:
            properties["relation_members"] = [dict(member) for member in self.relation_members]
        if self.building_relation_ids:
            properties["building_relation_ids"] = list(self.building_relation_ids)
        if self.decisions:
            properties["rendering_decisions"] = [item.to_dict() for item in self.decisions]
        if self.measurements:
            properties["resolved_measurements"] = [item.to_dict() for item in self.measurements]
        return {"type": "Feature", "properties": properties, "geometry": dict(self.geometry)}

    def with_geometry(self, geometry: dict[str, Any]) -> "SceneFeature":
        """Return a clipped/derived view without losing semantic identity."""
        return replace(self, geometry=dict(geometry))

    def with_decision(self, status: str, reason: str, stage: str = "profile") -> "SceneFeature":
        return replace(
            self,
            decisions=self.decisions + (FeatureDecision(status, reason, stage),),
        )

    def with_measurement(
        self, name: str, value: float, unit: str, source: str,
        confidence: str = "resolved",
    ) -> "SceneFeature":
        return replace(
            self,
            measurements=self.measurements + (
                ResolvedMeasurement(name, value, unit, source, confidence),
            ),
        )

    @property
    def is_renderable(self) -> bool:
        """Whether no authoritative stage has omitted this feature."""
        return not any(item.status == "omitted" for item in self.decisions)

    def decision_report(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "family": self.rule.family,
            "scene_type": self.rule.scene_type,
            "status": (
                "omitted" if not self.is_renderable
                else "generalised" if any(item.status == "generalised" for item in self.decisions)
                else "rendered"
            ),
            "decisions": [item.to_dict() for item in self.decisions],
            "measurements": [item.to_dict() for item in self.measurements],
        }


@dataclass(frozen=True)
class Scene:
    """Authoritative typed input to rendering: the mesher takes only this.

    Classification and vertical relationships are resolved exactly once
    here; ``to_geojson`` gives the feature collection back for the API.
    """

    features: tuple[SceneFeature, ...]
    vertical_relations: VerticalRelationGraph
    source_metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_geojson(cls, collection: dict[str, Any]) -> "Scene":
        features = tuple(
            SceneFeature.from_geojson(feature, fallback_id=str(index))
            for index, feature in enumerate(collection.get("features", []))
        )
        return cls(
            features=features,
            vertical_relations=build_vertical_relation_graph(features),
            source_metadata={
                key: value for key, value in collection.items()
                if key not in {"type", "features"}
            },
        )

    def to_geojson(self) -> dict[str, Any]:
        return {
            "type": "FeatureCollection",
            "features": [feature.to_geojson() for feature in self.features],
            **self.source_metadata,
        }

    def by_family(self, family: str) -> tuple[SceneFeature, ...]:
        return tuple(
            feature for feature in self.features
            if feature.rule.family == family
        )

    def by_type(self, *scene_types: str) -> tuple[SceneFeature, ...]:
        selected = set(scene_types)
        return tuple(
            feature for feature in self.features
            if feature.rule.scene_type in selected
        )

    def select(self, predicate: Callable[[SceneFeature], bool]) -> "Scene":
        """Return a scene subset with relationships recomputed for its nodes."""
        features = tuple(feature for feature in self.features if predicate(feature))
        return Scene(
            features=features,
            vertical_relations=build_vertical_relation_graph(features),
            source_metadata=dict(self.source_metadata),
        )

    def map_features(self, transform: Callable[[SceneFeature], SceneFeature]) -> "Scene":
        """Transform features and rebuild relationships without losing metadata."""
        features = tuple(transform(feature) for feature in self.features)
        return Scene(
            features=features,
            vertical_relations=build_vertical_relation_graph(features),
            source_metadata=dict(self.source_metadata),
        )


def _enabled(value: Any) -> bool:
    return str(value or "").strip().lower() not in {"", "0", "false", "no", "none"}


def _vertical_kind(feature: SceneFeature) -> str:
    """Classify explicit vertical intent without assigning a metric height."""
    tags = feature.tags
    bridge = _enabled(tags.get("bridge")) or feature.rule.vertical_policy == "bridge_deck"
    tunnel = (
        _enabled(tags.get("tunnel"))
        or str(tags.get("location", "")).lower() == "underground"
    )
    if bridge and tunnel:
        return "conflict"
    if bridge:
        return "bridge"
    if tunnel:
        return "tunnel"
    return "surface"


def _layer(tags: dict[str, Any]) -> int | None:
    """Read integer OSM layer ordering only; invalid/fractional values are unknown."""
    raw = tags.get("layer")
    try:
        text = str(raw).strip()
        if text and text.lstrip("+-").isdigit():
            return int(text)
    except (TypeError, ValueError):
        pass
    return None


def _intersects(left: SceneFeature, right: SceneFeature) -> bool:
    try:
        from shapely.geometry import shape
        return not shape(left.geometry).is_empty and shape(left.geometry).intersects(shape(right.geometry))
    except Exception as exc:
        record("scene", exc, left, outcome=FALLBACK)
        # A malformed geometry cannot safely imply a vertical relationship.
        return False


def _line_endpoints(feature: SceneFeature) -> set[tuple[float, float]]:
    """Return line endpoints for conservative OSM-node connectivity evidence."""
    geometry = feature.geometry
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "LineString" and len(coordinates) >= 2:
        return {tuple(coordinates[0]), tuple(coordinates[-1])}
    if geometry.get("type") == "MultiLineString":
        return {
            tuple(line[endpoint])
            for line in coordinates if len(line) >= 2
            for endpoint in (0, -1)
        }
    return set()


def _can_connect(left: SceneFeature, right: SceneFeature, left_kind: str, right_kind: str) -> bool:
    """Only emit connection edges where shared endpoints mean same-level travel."""
    if left.rule.scene_type != "TransportSurface" or right.rule.scene_type != "TransportSurface":
        return False
    if left_kind != "surface" or right_kind != "surface":
        return False
    return bool(_line_endpoints(left) & _line_endpoints(right))


def _road_water_pair(left: SceneFeature, right: SceneFeature):
    if left.rule.family == "road" and right.rule.family == "water":
        return left, right
    if right.rule.family == "road" and left.rule.family == "water":
        return right, left
    return None


def build_vertical_relation_graph(features: list[dict[str, Any]] | tuple[SceneFeature, ...]) -> VerticalRelationGraph:
    """Construct conservative vertical constraints from typed scene features.

    Geometric intersection is only a candidate relationship. Explicit bridge
    and tunnel intent wins; otherwise a differing valid ``layer`` supplies an
    ordering edge.  Ordinary crossing ways remain unresolved rather than being
    falsely fused.  The graph is deterministic and JSON-serialisable for API
    diagnostics and later elevation-profile resolution.
    """
    scene_features = tuple(
        item if isinstance(item, SceneFeature) else SceneFeature.from_geojson(item)
        for item in features
    )
    relations: set[tuple[str, str, str, str]] = set()
    conflicts: set[tuple[str, str, str, str]] = set()
    # Candidate pairs from a spatial index over shapes built once; a
    # malformed geometry cannot safely imply a vertical relationship.
    from shapely import STRtree
    from shapely.geometry import Point, shape

    shapes = []
    for feature in scene_features:
        try:
            geometry = shape(feature.geometry)
            shapes.append(geometry)
        except Exception as exc:
            record("scene", exc, feature, outcome=FALLBACK)
            shapes.append(Point())
    tree = STRtree(shapes)
    for index, left in enumerate(scene_features):
        left_kind = _vertical_kind(left)
        if left_kind == "conflict":
            conflicts.add((left.scene_id, left.scene_id, "conflicts", "bridge_and_tunnel"))
        if shapes[index].is_empty:
            continue
        try:
            hits = tree.query(shapes[index], predicate="intersects")
        except Exception as exc:
            record("scene", exc, left, outcome=FALLBACK)
            hits = []
        for other in sorted(int(k) for k in hits if int(k) > index):
            right = scene_features[other]
            if shapes[other].is_empty:
                continue
            road_water = _road_water_pair(left, right)
            if road_water is not None:
                road, water = road_water
                if _enabled(road.tags.get("ford")) or _enabled(water.tags.get("ford")):
                    relations.add((road.scene_id, water.scene_id, "connects", "ford"))
                    continue
                if str(water.tags.get("tunnel", "")).lower() == "culvert":
                    relations.add((water.scene_id, road.scene_id, "below", "culvert"))
                    continue
            right_kind = _vertical_kind(right)
            if left_kind == "conflict" or right_kind == "conflict":
                continue
            if left_kind == right_kind and left_kind in {"bridge", "tunnel"}:
                left_layer, right_layer = _layer(left.tags), _layer(right.tags)
                if left_layer is not None and right_layer is not None and left_layer != right_layer:
                    above, below = (left, right) if left_layer > right_layer else (right, left)
                    relations.add((above.scene_id, below.scene_id, "above", "layer_order"))
                else:
                    conflicts.add((left.scene_id, right.scene_id, "conflicts", "ambiguous_vertical_crossing"))
                continue
            if left_kind == "bridge" and right_kind == "tunnel":
                relations.add((left.scene_id, right.scene_id, "above", "bridge"))
                continue
            if left_kind == "tunnel" and right_kind == "bridge":
                relations.add((right.scene_id, left.scene_id, "above", "bridge"))
                continue
            if left_kind == "bridge":
                relations.add((left.scene_id, right.scene_id, "above", "bridge"))
            elif right_kind == "bridge":
                relations.add((right.scene_id, left.scene_id, "above", "bridge"))
            elif left_kind == "tunnel":
                relations.add((left.scene_id, right.scene_id, "below", "tunnel"))
            elif right_kind == "tunnel":
                relations.add((right.scene_id, left.scene_id, "below", "tunnel"))
            else:
                left_layer, right_layer = _layer(left.tags), _layer(right.tags)
                if left_layer is not None and right_layer is not None and left_layer != right_layer:
                    above, below = (left, right) if left_layer > right_layer else (right, left)
                    relations.add((above.scene_id, below.scene_id, "above", "layer_order"))
                elif _can_connect(left, right, left_kind, right_kind):
                    relations.add((left.scene_id, right.scene_id, "connects", "shared_endpoint"))

    for feature in scene_features:
        if _vertical_kind(feature) == "conflict":
            conflicts.add((feature.scene_id, feature.scene_id, "conflicts", "bridge_and_tunnel"))

    def make(values: set[tuple[str, str, str, str]]) -> tuple[VerticalRelation, ...]:
        return tuple(VerticalRelation(*value) for value in sorted(values))

    return VerticalRelationGraph(
        node_ids=tuple(sorted(feature.scene_id for feature in scene_features)),
        relations=make(relations),
        conflicts=make(conflicts),
    ).validate()


# Rule order is meaningful: a building part is more specific than a building,
# and a bridge is a structure carried above its underlying transport class.
SEMANTIC_REGISTRY: tuple[tuple[str, SemanticRule], ...] = (
    ("building_part", SemanticRule("building", "BuildingPart", "area", "elevated_part")),
    ("building", SemanticRule("building", "Building", "area", "grounded_volume")),
    ("bridge_support", SemanticRule("structure", "BridgeSupport", "point_or_area", "bridge_support")),
    ("bridge_outline", SemanticRule("structure", "BridgeStructure", "area", "bridge_deck")),
    ("wall", SemanticRule("structure", "Barrier", "line_or_area", "terrain_profile")),
    ("rail_platform", SemanticRule("railway", "RailPlatform", "area_or_line", "surface")),
    ("railway", SemanticRule("railway", "TransportSurface", "line_or_area", "transport")),
    ("parking", SemanticRule("road", "ParkingSurface", "area", "surface_or_underground")),
    ("aeroway", SemanticRule("road", "TransportSurface", "line_or_area", "transport")),
    ("active_travel", SemanticRule("road", "ActiveTravelSurface", "line_or_area", "surface")),
    ("road", SemanticRule("road", "TransportSurface", "line_or_area", "transport")),
    ("coastline", SemanticRule("water", "Coastline", "line", "shore_constraint")),
    ("watercourse", SemanticRule("water", "Watercourse", "line_or_area", "flowing_water")),
    ("water", SemanticRule("water", "WaterBody", "area", "flat_water")),
    ("breakline", SemanticRule("terrain", "Breakline", "line", "terrain_breakline")),
    ("structure", SemanticRule("structure", "LandmarkStructure", "class_dependent", "structure")),
    ("landcover", SemanticRule("landcover", "LandcoverRegion", "area", "terrain_material")),
    ("other", SemanticRule("other", "Unclassified", "metadata_only", "none")),
)
_RULES = dict(SEMANTIC_REGISTRY)
# Leisure areas that are ground cover rather than facilities.
_LANDCOVER_LEISURE = frozenset(
    name for name, key, _label, _material in LANDCOVER_CLASSES if key == "leisure")
_LANDCOVER_AMENITY = frozenset(
    name for name, key, _label, _material in LANDCOVER_CLASSES if key == "amenity")


# Landmarks mapped without a building tag, drawn as buildings (their default
# heights are buildings.landmark_heights_m). Those mapped as a single point
# print as a pin one minimum wall wide.
LANDMARK_TYPES = frozenset({
    "tower", "water_tower", "communications_tower", "lighthouse", "chimney",
    "silo", "storage_tank", "gasometer",
})
PIN_LANDMARK_TYPES = frozenset({
    "tower", "water_tower", "communications_tower", "lighthouse", "chimney",
})


def landmark_type(tags: dict[str, Any]) -> str | None:
    """The landmark kind of raw tags (a man_made value or ``monument``)."""
    if tags.get("man_made") in LANDMARK_TYPES:
        return str(tags["man_made"])
    if tags.get("historic") == "monument":
        return "monument"
    return None


def is_building(tags: dict[str, Any]) -> bool:
    """``building`` is set to anything but ``no``."""
    return _tag_set(tags.get("building"))


def is_building_part(tags: dict[str, Any]) -> bool:
    """``building:part`` is set to anything but ``no``: outlines carry ``=no``."""
    return _tag_set(tags.get("building:part"))


def _tag_set(value: Any) -> bool:
    return bool(value) and str(value).strip().lower() != "no"


def is_pin_landmark(tags: dict[str, Any]) -> bool:
    """A landmark that still prints when mapped only as a point."""
    return tags.get("man_made") in PIN_LANDMARK_TYPES


def barrier_type(tags: dict[str, Any]) -> str | None:
    """The barrier kind; ``historic=citywalls`` alone counts as a city wall."""
    barrier = tags.get("barrier")
    if not barrier and tags.get("historic") == "citywalls":
        return "city_wall"
    return barrier


def semantic_rule(tags: dict[str, Any]) -> SemanticRule:
    """Return the most specific registered semantic rule for raw OSM tags."""
    if is_building_part(tags):
        key = "building_part"
    elif is_building(tags) or landmark_type(tags):
        key = "building"
    elif tags.get("bridge:support") or tags.get("man_made") == "bridge_pier":
        key = "bridge_support"
    elif tags.get("man_made") == "bridge":
        key = "bridge_outline"
    elif barrier_type(tags) in {"wall", "retaining_wall", "city_wall", "fence", "hedge"}:
        key = "wall"
    elif tags.get("railway") or tags.get("public_transport") == "platform":
        key = "rail_platform" if (
            tags.get("railway") == "platform"
            or tags.get("public_transport") == "platform"
        ) else "railway"
    elif tags.get("amenity") == "parking":
        key = "parking"
    elif tags.get("aeroway") in {
        "runway", "taxiway", "airstrip", "apron", "helipad", "heliport",
    }:
        key = "aeroway"
    elif tags.get("highway") in {"footway", "path", "cycleway", "pedestrian", "steps"}:
        key = "active_travel"
    elif tags.get("highway"):
        key = "road"
    elif tags.get("natural") == "coastline":
        key = "coastline"
    elif tags.get("waterway"):
        key = "watercourse"
    elif (tags.get("natural") == "water" or tags.get("water")
          or tags.get("landuse") == "reservoir"):
        key = "water"
    elif tags.get("natural") == "cliff" or tags.get("man_made") == "embankment":
        key = "breakline"
    elif tags.get("man_made") or tags.get("historic") or tags.get("amenity") == "shelter":
        key = "structure"
    elif (tags.get("landuse") or tags.get("natural")
          or tags.get("leisure") in _LANDCOVER_LEISURE
          or tags.get("amenity") in _LANDCOVER_AMENITY):
        key = "landcover"
    else:
        key = "other"
    return _RULES[key]


def semantic_properties(tags: dict[str, Any]) -> dict[str, str]:
    """Serialize a semantic rule into normalized GeoJSON feature properties."""
    rule = semantic_rule(tags)
    return {
        "semantic_family": rule.family,
        "scene_type": rule.scene_type,
        "geometry_policy": rule.geometry_policy,
        "vertical_policy": rule.vertical_policy,
    }
