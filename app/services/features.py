"""Feature classification by OSM tags, and the widths and heights the model gives them."""
from __future__ import annotations

import math

from .geo import BBoxMetrics, _geometry_to_lonlat, _geometry_to_metric
from .measurements import parse_osm_gauge, parse_osm_length
from .scene import barrier_type, SceneFeature
from ..render_profiles import MeshSettings, NEUTRAL_SETTINGS


_WATER_STRUCTURE_TYPES = {
    "pier",
    "breakwater",
    "jetty",
    "groyne",
    "dyke",
}


def _is_wall_barrier(tags: dict) -> bool:
    return barrier_type(tags) in ("wall", "retaining_wall", "city_wall")


def _is_mapped_barrier(tags: dict) -> bool:
    return barrier_type(tags) in ("wall", "retaining_wall", "city_wall", "fence", "hedge")


def _barrier_enabled(tags: dict, defaults: MeshSettings | None = None) -> bool:
    """Return whether a mapped boundary is selected by the render profile."""
    kind = barrier_type(tags)
    defaults = defaults or NEUTRAL_SETTINGS
    if kind in {"wall", "city_wall"}:
        return bool(defaults.walls)
    if kind == "retaining_wall":
        return bool(defaults.retaining_walls)
    return getattr(defaults, f"{kind}s") == "symbolic"


def _is_water_structure(tags: dict) -> bool:
    return tags.get("man_made") in _WATER_STRUCTURE_TYPES


def _water_structure_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    width = parse_osm_length(tags.get("width"))
    if width is not None and 0.1 <= width <= 100.0:
        return width
    defaults = defaults or NEUTRAL_SETTINGS
    widths = defaults.water_structure_widths_m
    return float(widths[tags["man_made"]])


def _water_structure_height_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    for key in ("height", "est_height"):
        height = parse_osm_length(tags.get(key))
        if height is not None:
            return height
    return float((defaults or NEUTRAL_SETTINGS).default_water_structure_height_m)


def _water_structure_footprint_geometry(
    geom, tags: dict, defaults: MeshSettings | None = None,
):
    """Buffer a water-edge structure line to its printable real-world width."""
    if geom.geom_type not in ("LineString", "MultiLineString"):
        return geom
    from shapely.affinity import scale

    centre_lat = geom.centroid.y
    metres_per_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    metres_per_lat = 111_320.0
    if metres_per_lon <= 0:
        return geom
    metric = scale(
        geom, xfact=metres_per_lon, yfact=metres_per_lat, origin=(0, 0)
    )
    buffered = metric.buffer(_water_structure_width_m(tags, defaults) / 2.0)
    return scale(
        buffered, xfact=1.0 / metres_per_lon, yfact=1.0 / metres_per_lat,
        origin=(0, 0),
    )


def _wall_height_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """Return a wall's real-world height, preferring explicit mapping tags."""
    explicit = parse_osm_length(tags.get("height"))
    if explicit is not None and explicit > 0:
        return explicit
    estimated = parse_osm_length(tags.get("est_height"))
    if estimated is not None and estimated > 0:
        return estimated
    defaults = defaults or NEUTRAL_SETTINGS
    heights = defaults.wall_heights_m
    kind = barrier_type(tags)
    if kind in {"fence", "hedge"}:
        return float(getattr(defaults, f"{kind}_height_m"))
    return float(heights.get(kind, 1.5))


def thin_line_policy(family: str, defaults: MeshSettings | None) -> str:
    """``literal``, ``exaggerate`` or ``omit`` for a line family below the minimum wall."""
    return str(getattr(defaults or NEUTRAL_SETTINGS, f"generalise_{family}"))


def _minimum_wall_mm(defaults: MeshSettings | None, fallback: float) -> float:
    """The printer's minimum wall in mm, or ``fallback`` when not given."""
    value = (defaults or NEUTRAL_SETTINGS).minimum_wall_mm
    return float(value) if value is not None else fallback


def _printable_width(family: str, width: float, defaults: MeshSettings | None) -> float:
    if thin_line_policy(family, defaults) == "exaggerate":
        return max(width, float((defaults or NEUTRAL_SETTINGS).minimum_wall_m or 0.0))
    return width


def _wall_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """The mapped width, widened to the minimum wall when the profile says so."""
    return _printable_width("walls", _mapped_wall_width_m(tags, defaults), defaults)


def _mapped_wall_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """Return a wall's real-world thickness, preferring explicit mapping tags."""
    width = parse_osm_length(tags.get("width"))
    if width is not None and 0.05 <= width <= 10.0:
        return width
    defaults = defaults or NEUTRAL_SETTINGS
    widths = defaults.wall_widths_m
    kind = barrier_type(tags)
    if kind in {"fence", "hedge"}:
        return float(getattr(defaults, f"{kind}_width_m"))
    return float(widths.get(kind, 0.3))


def _wall_footprint_geometry(geom, tags: dict, defaults: MeshSettings | None = None):
    """Buffer a wall centre line by its real-world thickness in local metres."""
    if geom.geom_type not in ("LineString", "MultiLineString"):
        return geom
    from shapely.affinity import scale

    centre_lat = geom.centroid.y
    metres_per_lon = 111_320.0 * math.cos(math.radians(centre_lat))
    metres_per_lat = 111_320.0
    if metres_per_lon <= 0:
        return geom
    metric = scale(
        geom, xfact=metres_per_lon, yfact=metres_per_lat, origin=(0, 0)
    )
    buffered = metric.buffer(_wall_width_m(tags, defaults) / 2.0)
    return scale(
        buffered, xfact=1.0 / metres_per_lon, yfact=1.0 / metres_per_lat,
        origin=(0, 0),
    )


def _road_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """The mapped width, widened to the minimum wall when the profile says so."""
    return _printable_width("roads", _mapped_road_width_m(tags, defaults), defaults)


def _mapped_road_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """Return an OSM road width, prioritising explicit mapping tags."""
    width = parse_osm_length(tags.get("width"))
    if width is not None and 1.0 <= width <= 100.0:
        return width
    try:
        lanes = float(str(tags.get("lanes", "")))
        if 0 < lanes <= 12:
            defaults = defaults or NEUTRAL_SETTINGS
            return max(
                float(defaults.minimum_lanes_width_m),
                lanes * float(defaults.lane_width_m),
            )
    except ValueError:
        pass
    defaults = defaults or NEUTRAL_SETTINGS
    widths = defaults.road_widths_m
    return float(widths.get(
        tags.get("highway") or tags.get("aeroway"),
        defaults.fallback_road_width_m,
    ))


def _is_crossing(tags: dict) -> bool:
    """Crossings are markings on the carriageway, not a printable surface."""
    return (
        tags.get("highway") == "crossing"
        or tags.get("footway") == "crossing"
    )


_ACTIVE_TRAVEL_HIGHWAYS = {"footway", "path", "cycleway", "pedestrian", "steps"}


_SURFACE_AEROWAY_TYPES = {
    "runway", "taxiway", "airstrip", "apron", "helipad", "heliport",
}


def _is_surface_aeroway(tags: dict) -> bool:
    return tags.get("aeroway") in _SURFACE_AEROWAY_TYPES


def _is_active_travel(tags: dict) -> bool:
    """Whether a highway is a walk/cycle/step surface rather than carriageway."""
    return tags.get("highway") in _ACTIVE_TRAVEL_HIGHWAYS


def _sidewalk_tag_sides(tags: dict, *, infer_all: bool = False) -> tuple[bool, bool]:
    """Return the mapped, or explicitly profile-requested, sidewalk sides."""
    value = str(tags.get("sidewalk", "")).strip().lower()
    left = value in {"both", "left", "yes", "separate"} or _tag_is_enabled(tags.get("sidewalk:left"))
    right = value in {"both", "right", "yes", "separate"} or _tag_is_enabled(tags.get("sidewalk:right"))
    if infer_all and not (left or right):
        return True, True
    return left, right


def _tag_is_enabled(value) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() not in ("", "no", "false", "0")


def _road_vertical_kind(tags: dict) -> str:
    """Classify a road without interpreting OSM layer as a metric height."""
    is_bridge = _tag_is_enabled(tags.get("bridge"))
    is_tunnel = (
        _tag_is_enabled(tags.get("tunnel"))
        or tags.get("location") in ("underground", "underwater")
    )
    if is_bridge and is_tunnel:
        return "conflict"
    if is_bridge:
        return "bridge"
    if is_tunnel:
        return "tunnel"
    return "surface"


_SURFACE_RAILWAY_TYPES = {
    "rail",
    "light_rail",
    "narrow_gauge",
    "tram",
    "funicular",
}


_INACTIVE_RAILWAY_TYPES = {
    "abandoned",
    "construction",
    "disused",
    "razed",
    "proposed",
}


def _is_railway_feature(tags: dict) -> bool:
    return bool(
        tags.get("railway")
        or tags.get("abandoned:railway")
        or tags.get("construction:railway")
        or tags.get("disused:railway")
        or tags.get("proposed:railway")
        or tags.get("razed:railway")
    )


def _railway_omission_reason(tags: dict) -> str | None:
    """Explain why a railway cannot be stamped onto the terrain surface."""
    railway = tags.get("railway")
    if railway in _INACTIVE_RAILWAY_TYPES or any(
        tags.get(key)
        for key in (
            "abandoned:railway",
            "construction:railway",
            "disused:railway",
            "proposed:railway",
            "razed:railway",
        )
    ):
        return "inactive"
    if railway not in _SURFACE_RAILWAY_TYPES:
        return "unsupported_type"
    is_bridge = _tag_is_enabled(tags.get("bridge"))
    is_tunnel = (
        _tag_is_enabled(tags.get("tunnel"))
        or tags.get("location") in ("underground", "underwater")
    )
    if is_bridge and is_tunnel:
        return "vertical_conflict"
    if is_bridge:
        return "bridge"
    if is_tunnel:
        return "tunnel"
    if tags.get("covered") not in (None, "", "no"):
        return "non_surface"
    if tags.get("location") in ("underground", "underwater", "overground"):
        return "non_surface"
    # ``layer`` only orders crossing ways; a street-running tram on layer=1
    # (kept above a metro tunnel) is still on the ground.
    return None


def _rail_platform_is_underground(tags: dict) -> bool:
    """A platform in a tunnel or an underground station (a metro platform).

    ``layer`` and ``level`` alone do not count: a covered or indoor platform
    may still be at ground level.
    """
    return (
        _tag_is_enabled(tags.get("tunnel"))
        or tags.get("location") in ("underground", "underwater")
    )


def _railway_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """The mapped width, widened to the minimum wall when the profile says so."""
    return _printable_width("railways", _mapped_railway_width_m(tags, defaults), defaults)


def _mapped_railway_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """Approximate the printable track-bed width from width or rail gauge."""
    width = parse_osm_length(tags.get("width"))
    if width is not None and 1.0 <= width <= 30.0:
        return width
    gauge = parse_osm_gauge(tags.get("gauge"))
    defaults = defaults or NEUTRAL_SETTINGS
    if gauge is not None:
        return max(
            float(defaults.railway_minimum_gauge_width_m),
            gauge + float(defaults.railway_gauge_side_allowance_m),
        )
    return float(defaults.tram_default_width_m if tags.get("railway") == "tram"
                 else defaults.railway_default_width_m)


def _is_surface_parking(tags: dict) -> bool:
    """Return whether a parking feature describes an exterior ground surface."""
    if tags.get("amenity") != "parking":
        return False
    return tags.get("parking", "surface") in {
        "surface",
        "street_side",
        "lane",
        "layby",
        "on_kerb",
        "half_on_kerb",
        "shoulder",
    }


_SURFACE_WATERWAY_TYPES = {
    "river",
    "stream",
    "canal",
    "drain",
    "ditch",
    "tidal_channel",
    "riverbank",
}


def _is_surface_water(tags: dict) -> bool:
    if tags.get("location") in ("underground", "underwater"):
        return False
    if tags.get("tunnel") not in (None, "", "no"):
        return False
    if tags.get("covered") not in (None, "", "no"):
        return False
    if tags.get("natural") == "water" or tags.get("landuse") == "reservoir":
        return True
    if tags.get("water") not in (None, "", "no"):
        return True
    if tags.get("waterway") not in _SURFACE_WATERWAY_TYPES:
        return False
    return True


def _waterway_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    """The mapped width, widened to the minimum wall when the profile says so."""
    return _printable_width("waterways", _mapped_waterway_width_m(tags, defaults), defaults)


def _mapped_waterway_width_m(tags: dict, defaults: MeshSettings | None = None) -> float:
    width = parse_osm_length(tags.get("width"))
    if width is not None and 0.2 <= width <= 5000:
        return width
    defaults = defaults or NEUTRAL_SETTINGS
    widths = defaults.waterway_widths_m
    if widths is None:
        widths = {"river": 12.0, "canal": 8.0, "tidal_channel": 6.0,
                  "stream": 3.0, "ditch": 1.5, "drain": 1.0}
    return float(widths.get(
        tags.get("waterway"), defaults.fallback_waterway_width_m
    ))


def resolve_feature_measurements(
    feature: SceneFeature, defaults: MeshSettings | None = None,
) -> list[dict[str, object]]:
    """Resolve mesh-relevant metric values with explicit provenance.

    This is shared by preview and export so reported values cannot drift from
    the geometry helpers above.
    """
    tags = feature.tags
    defaults = defaults or NEUTRAL_SETTINGS
    resolved: list[dict[str, object]] = []

    def add(name: str, value: float, source: str, confidence: str) -> None:
        resolved.append({
            "name": name, "value": float(value), "unit": "m",
            "source": source, "confidence": confidence,
        })

    if tags.get("highway") or _is_surface_aeroway(tags):
        explicit = parse_osm_length(tags.get("width"))
        if explicit is not None and 1.0 <= explicit <= 100.0:
            source, confidence = "osm:width", "tagged"
        else:
            try:
                lanes = float(str(tags.get("lanes", "")))
            except ValueError:
                lanes = 0.0
            if 0 < lanes <= 12:
                source, confidence = "osm:lanes+profile:lane_width_m", "derived"
            else:
                kind = tags.get("highway") or tags.get("aeroway")
                widths = defaults.road_widths_m
                source = (
                    f"profile:road_widths_m.{kind}"
                    if kind in widths else "profile:fallback_road_width_m"
                )
                confidence = "inferred"
        add("surface_width", _mapped_road_width_m(tags, defaults), source, confidence)
        add("surface_offset", -float(defaults.road_recess_m),
            "profile:road_recess_m", "profile")
    elif feature.rule.scene_type == "RailPlatform":
        explicit = parse_osm_length(tags.get("width"))
        add("platform_width", explicit if explicit is not None else float(
            defaults.rail_platform_default_width_m
        ), "osm:width" if explicit is not None else
            "profile:rail_platform_default_width_m",
            "tagged" if explicit is not None else "inferred")
        explicit_height = parse_osm_length(tags.get("height"))
        add("platform_height", explicit_height if explicit_height is not None else float(
            defaults.rail_platform_height_m
        ), "osm:height" if explicit_height is not None else
            "profile:rail_platform_height_m",
            "tagged" if explicit_height is not None else "inferred")
    elif feature.rule.family == "railway" and _is_railway_feature(tags):
        explicit = parse_osm_length(tags.get("width"))
        gauge = parse_osm_gauge(tags.get("gauge"))
        if explicit is not None and 1.0 <= explicit <= 30.0:
            source, confidence = "osm:width", "tagged"
        elif gauge is not None:
            source, confidence = "osm:gauge+profile:gauge_allowance", "derived"
        else:
            source = (
                "profile:tram_default_width_m" if tags.get("railway") == "tram"
                else "profile:railway_default_width_m"
            )
            confidence = "inferred"
        add("track_bed_width", _mapped_railway_width_m(tags, defaults), source, confidence)
        add("surface_offset", float(defaults.railway_offset_m),
            "profile:railway_offset_m", "profile")
    elif tags.get("waterway") in _SURFACE_WATERWAY_TYPES:
        explicit = parse_osm_length(tags.get("width"))
        if explicit is not None and 0.2 <= explicit <= 5000:
            source, confidence = "osm:width", "tagged"
        else:
            widths = defaults.waterway_widths_m or {}
            kind = tags.get("waterway")
            source = (
                f"profile:waterway_widths_m.{kind}"
                if kind in widths else "profile:fallback_waterway_width_m"
            )
            confidence = "inferred"
        add("surface_width", _mapped_waterway_width_m(tags, defaults), source, confidence)
        add("surface_offset", -float(defaults.flowing_water_recess_m),
            "profile:flowing_water_recess_m", "profile")

    if _bridge_family(tags) is not None or _is_bridge_structure(tags):
        add("deck_thickness", float(defaults.bridge_deck_thickness_m),
            "profile:bridge_deck_thickness_m", "profile")
    tunnel_family = (
        "road" if tags.get("highway") and _road_vertical_kind(tags) == "tunnel"
        else "railway" if tags.get("railway") in _SURFACE_RAILWAY_TYPES
        and _railway_omission_reason(tags) == "tunnel"
        else None
    )
    if tunnel_family is not None:
        from .portals import PEDESTRIAN_HIGHWAYS

        if tunnel_family == "road" and tags.get("highway") in PEDESTRIAN_HIGHWAYS:
            tunnel_family = "pedestrian"
        add("portal_clear_height", float(getattr(defaults, f"tunnel_{tunnel_family}_clear_height_m")),
            f"profile:tunnel_{tunnel_family}_clear_height_m", "profile")
        add("portal_headwall_thickness", float(defaults.tunnel_headwall_thickness_m), "profile:tunnel_headwall_thickness_m", "profile")
    if str(tags.get("tunnel", "")).lower() == "culvert" and tags.get("waterway"):
        add("culvert_clear_height", float(defaults.culvert_clear_height_m), "profile:culvert_clear_height_m", "profile")
    return resolved


def _print_tolerance_m(render_defaults: MeshSettings | None) -> float:
    """A tenth of a millimetre on the print, in metres: outline detail below
    it does not show, however fine the nozzle."""
    minimum_wall_m = float((render_defaults or NEUTRAL_SETTINGS).minimum_wall_m or 0.0)
    minimum_wall_mm = float((render_defaults or NEUTRAL_SETTINGS).minimum_wall_mm or 0.0)
    if minimum_wall_m <= 0 or minimum_wall_mm <= 0:
        return 0.0
    return 0.1 * minimum_wall_m / minimum_wall_mm


def _base_floor(bbox: BBoxMetrics, render_defaults: MeshSettings | None,
                lowest_surface_z: float = 0.0) -> float:
    """Model-relative Z of the model's underside.

    With a profile, the base is ``base_thickness_m`` below the lowest surface.
    Without one (direct mesher calls), keep the historical heuristic.
    """
    thickness = (render_defaults or NEUTRAL_SETTINGS).base_thickness_m
    if thickness is not None:
        return min(lowest_surface_z, 0.0) - float(thickness)
    return min(-1.05, -0.01 * min(bbox.width_m, bbox.height_m),
               lowest_surface_z - 0.05)


def _bridge_family(tags: dict) -> str | None:
    if tags.get("highway") and _road_vertical_kind(tags) == "bridge":
        return "road"
    if (
        tags.get("railway") in _SURFACE_RAILWAY_TYPES
        and _railway_omission_reason(tags) == "bridge"
    ):
        return "railway"
    return None


def _is_bridge_structure(tags: dict) -> bool:
    """Return whether tags describe a mapped bridge deck outline."""
    return tags.get("man_made") == "bridge"


def _is_bridge_support(tags: dict) -> bool:
    return bool(
        tags.get("bridge:support")
        or tags.get("man_made") == "bridge_pier"
    )


def _is_flowing_water(tags: dict) -> bool:
    return (
        tags.get("waterway") in _SURFACE_WATERWAY_TYPES
        or tags.get("water") in ("river", "canal")
    )


# Families whose areas are trimmed below the minimum wall (buildings have
# their own rules, R4).
_TRIMMED_AREA_FAMILIES = frozenset({"water", "landcover", "structure", "road", "railway"})


def _thin_line(feature: SceneFeature, defaults: MeshSettings) -> tuple[str, float] | None:
    """The line family and mapped width of a feature drawn as a buffered line."""
    if feature.geometry.get("type") not in ("LineString", "MultiLineString"):
        return None
    tags = feature.tags
    if feature.rule.scene_type == "Barrier":
        return "walls", _mapped_wall_width_m(tags, defaults)
    if tags.get("highway") or _is_surface_aeroway(tags):
        return "roads", _mapped_road_width_m(tags, defaults)
    if (feature.rule.family == "railway" and feature.rule.scene_type != "RailPlatform"
            and _is_railway_feature(tags)):
        return "railways", _mapped_railway_width_m(tags, defaults)
    if tags.get("waterway") in _SURFACE_WATERWAY_TYPES:
        return "waterways", _mapped_waterway_width_m(tags, defaults)
    return None


def print_scale_decision(feature: SceneFeature, defaults: MeshSettings | None):
    """Generalise one feature to the printer's minimum wall.

    Returns ``(feature, status, reason)`` (the feature may have a trimmed
    geometry), or ``None`` when it prints as mapped.  Lines below the width
    follow their family's policy: kept (``printed_below_minimum_wall``),
    widened (``widened_to_minimum_wall``; the mesher widens them) or left out
    (``below_minimum_wall``).  Areas are trimmed like building footprints
    without thickening (``trimmed_to_minimum_wall``), or left out when
    nothing printable remains.
    """
    defaults = defaults or NEUTRAL_SETTINGS
    minimum = float(defaults.minimum_wall_m or 0.0)
    if minimum <= 0 or not feature.is_renderable:
        return None
    line = _thin_line(feature, defaults)
    if line is not None:
        family, width = line
        if width >= minimum:
            return None
        policy = thin_line_policy(family, defaults)
        if family == "walls" and barrier_type(feature.tags) in {"fence", "hedge"}:
            policy = "exaggerate"
        return feature, *{
            "literal": ("rendered", "printed_below_minimum_wall"),
            "exaggerate": ("generalised", "widened_to_minimum_wall"),
            "omit": ("omitted", "below_minimum_wall"),
        }[policy]
    if (defaults.generalise_areas != "trim"
            or feature.rule.family not in _TRIMMED_AREA_FAMILIES
            or feature.geometry.get("type") not in ("Polygon", "MultiPolygon")):
        return None
    from shapely.geometry import mapping, shape

    from .buildings import generalise_footprint

    geometry = shape(feature.geometry)
    if geometry.is_empty:
        return None
    centre = geometry.centroid
    origin = (centre.x, centre.y)
    report = {"holes_filled": 0, "thickened": 0, "dropped_thin": 0,
              "appendages_thickened": 0, "trimmed": 0}
    trimmed = generalise_footprint(_geometry_to_metric(geometry, origin), minimum, False, report)
    if not any(report.values()):
        return None
    if trimmed.is_empty:
        return feature, "omitted", "below_minimum_wall"
    return (feature.with_geometry(mapping(_geometry_to_lonlat(trimmed, origin))),
            "generalised", "trimmed_to_minimum_wall")


def feature_decision_report(
    feature: SceneFeature,
    render_defaults: MeshSettings | None = None,
    *,
    include_sea: bool = True,
    include_rivers: bool = True,
    include_lakes: bool = True,
    include_structures: bool = True,
) -> dict:
    """Return one feature's authoritative inclusion decision.

    Besides the profile decisions already recorded on the feature, this applies
    the switches the mesher honours itself (sea, rivers, lakes, water-side
    structures and per-kind barriers) and the omissions it discovers at
    runtime, so the pre-export summary and the export statistics share one
    answer.
    """
    report = feature.decision_report()
    defaults = render_defaults or NEUTRAL_SETTINGS
    tags = feature.tags
    runtime_reason = None
    if feature.is_renderable:
        if feature.rule.scene_type == "Coastline" and not include_sea:
            runtime_reason = "sea_disabled"
        elif feature.rule.family == "water" and _is_surface_water(tags):
            if _is_flowing_water(tags):
                runtime_reason = None if include_rivers else "rivers_disabled"
            elif not include_lakes:
                runtime_reason = "lakes_disabled"
        elif (feature.rule.family == "structure" and _is_water_structure(tags)
                and not include_structures):
            runtime_reason = "structures_disabled"
        elif (feature.rule.scene_type == "Barrier"
                and not _barrier_enabled(tags, defaults)):
            runtime_reason = f"{barrier_type(tags) or 'boundary'}_policy_off"
    if runtime_reason is None and feature.is_renderable and tags.get("highway"):
        vertical_kind = _road_vertical_kind(tags)
        if vertical_kind == "tunnel":
            runtime_reason = "road_tunnel"
        elif vertical_kind == "conflict":
            runtime_reason = "road_vertical_conflict"
        elif tags.get("highway") == "steps" and defaults.steps == "omit":
            runtime_reason = "steps_policy_omit"
    if (runtime_reason is None and feature.is_renderable
            and feature.rule.family == "railway"
            and feature.rule.scene_type != "RailPlatform"):
        railway_reason = _railway_omission_reason(tags)
        if railway_reason not in (None, "bridge"):
            runtime_reason = f"railway_{railway_reason}"
    if (runtime_reason is None and feature.is_renderable
            and feature.rule.scene_type == "RailPlatform"
            and _rail_platform_is_underground(tags)):
        runtime_reason = "rail_platform_underground"
    if (runtime_reason is None and feature.is_renderable
            and feature.rule.family == "structure" and not (
                _is_bridge_structure(tags)
                or _is_wall_barrier(tags)
                or _is_water_structure(tags)
            )):
        runtime_reason = "unsupported_family"
    if runtime_reason:
        report["status"] = "omitted"
        report["decisions"].append({
            "status": "omitted", "reason": runtime_reason, "stage": "mesh",
        })
    elif feature.is_renderable and tags.get("highway") and any(
        _sidewalk_tag_sides(
            tags, infer_all=defaults.sidewalks == "infer_all",
        )
    ):
        report["status"] = "generalised"
        report["decisions"].append({
            "status": "generalised",
            "reason": "inferred_sidewalk_band",
            "stage": "mesh",
        })
    return report
