from __future__ import annotations


from typing import Any

from .measurements import parse_osm_length
from ..render_profiles import NEUTRAL_SETTINGS, MeshSettings
from .scene import landmark_type



def _floor_height(tags: dict[str, Any], defaults: MeshSettings | None = None) -> float:
    btype = str(tags.get("building") or tags.get("building:part") or "").lower()
    defaults = defaults or NEUTRAL_SETTINGS
    return float(
        defaults.house_floor_height_m
        if "house" in btype
        else defaults.default_floor_height_m
    )


def estimate_height(
    tags: dict[str, Any], defaults: MeshSettings | None = None,
) -> tuple[float, str]:
    """Return `(height_m, source)` using standard OSM height semantics.

    ``height`` is the standard total building height. The deprecated
    ``building:height`` spelling remains a lower-priority compatibility
    fallback for existing data.
    """
    if not tags:
        return float((defaults or NEUTRAL_SETTINGS).default_building_height_m), "default"

    explicit = parse_osm_length(tags.get("height"))
    if explicit is not None:
        return explicit, "height"

    legacy = parse_osm_length(tags.get("building:height"))
    if legacy is not None:
        return legacy, "building:height_legacy"

    if "building:levels" in tags:
        try:
            raw_levels = str(tags["building:levels"]).strip()
            levels = int(raw_levels)
            if levels <= 0 or str(levels) != raw_levels:
                raise ValueError
            return levels * _floor_height(tags, defaults), "building:levels"
        except (TypeError, ValueError):
            pass

    settings = defaults or NEUTRAL_SETTINGS
    typology = settings.typology_heights_m
    btype = str(tags.get("building", "")).lower()
    if btype in typology:
        return typology[btype], "typology_default"
    # A tower or tank also tagged building=yes takes its landmark height.
    landmarks = settings.landmark_heights_m
    kind = landmark_type(tags)
    if kind in landmarks:
        return float(landmarks[kind]), "landmark_default"

    return float(settings.default_building_height_m), "default"


def estimate_min_height(
    tags: dict[str, Any], defaults: MeshSettings | None = None,
) -> tuple[float, str]:
    """Return the bottom of a building volume above its ground datum."""
    raw_height = tags.get("min_height")
    if str(raw_height).strip() in ("0", "0.0"):
        return 0.0, "min_height"
    explicit = parse_osm_length(raw_height)
    if explicit is not None:
        return explicit, "min_height"

    if "building:min_level" in tags:
        try:
            raw_level = str(tags["building:min_level"]).strip()
            level = int(raw_level)
            if level < 0 or str(level) != raw_level:
                raise ValueError
            return level * _floor_height(tags, defaults), "building:min_level"
        except (TypeError, ValueError):
            pass
    return 0.0, "ground"
