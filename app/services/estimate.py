"""Rough time of a preview and a build, before anything is built.
"""

from __future__ import annotations

from typing import Any

# Preview: seconds per grid point and per OSM element. Buildings, roads and
# railways cost about the same, so they share one cost (a profile with only
# one of them is not left at zero).
_PREVIEW_PER_POINT_S = 0.00014
_PREVIEW_PER_ELEMENT_S = {
    "buildings": 0.0043,
    "roads": 0.0043,
    "railways": 0.0043,
    "landuse": 0.0048,
    "water": 0.0013,
    "structures": 0.0055,
}
# Build: _BUILD_K × size ** _BUILD_EXPONENT seconds, where size is the
# elements of the families the profile builds plus _BUILD_POINT_WEIGHT per
# grid point. Families fetched only to shape the ground (building
# footprints with buildings off) do not count.
_BUILD_K = 0.0181
_BUILD_EXPONENT = 1.12
_BUILD_POINT_WEIGHT = 0.0165

_FAMILY_LABELS = {
    "buildings": "buildings",
    "roads": "roads and paths",
    "landuse": "land-cover areas",
    "water": "water features",
    "railways": "railways",
    "structures": "walls and structures",
}
# Preview and build together longer than this are "long" (shown in amber;
# a usual 1.6 km city patch at 1:5000 is about 4 min); longer than
# VERY_LONG_S the UI asks before starting.
LONG_S = 10 * 60
VERY_LONG_S = 30 * 60


def estimate_cost(points: int, counts: dict[str, int],
                  built: set[str] | None = None) -> dict[str, Any]:
    """Seconds for the preview and the build, and what costs most.

    ``built`` names the families the profile turns into parts; ``None``
    means all of them.
    """
    preview = points * _PREVIEW_PER_POINT_S + sum(
        count * _PREVIEW_PER_ELEMENT_S.get(family, 0.0043)
        for family, count in counts.items())
    sizes = {"terrain": points * _BUILD_POINT_WEIGHT}
    for family, count in counts.items():
        if built is None or family in built:
            sizes[family] = float(count)
    size = sum(sizes.values())
    build = _BUILD_K * size ** _BUILD_EXPONENT if size > 0 else 0.0
    # The build time shared out by each family's part of the size.
    labels = {"terrain": "terrain grid points", **_FAMILY_LABELS}
    parts = [
        {"family": family, "label": labels.get(family, family),
         "count": points if family == "terrain" else counts[family],
         "seconds": round(build * share / size) if size else 0}
        for family, share in sizes.items()
    ]
    parts.sort(key=lambda part: -part["seconds"])
    total = preview + build
    level = "very_long" if total > VERY_LONG_S else "long" if total > LONG_S else "ok"
    return {
        "preview_s": round(preview),
        "build_s": round(build),
        "level": level,
        "parts": parts,
    }


def built_families(layers: Any) -> set[str]:
    """The counted families a profile's layers turn into parts."""
    built = {"water"}
    if layers.buildings:
        built.add("buildings")
    if layers.roads:
        built.add("roads")
    if layers.railways:
        built.add("railways")
    if layers.landcover:
        built.add("landuse")
    if layers.walls or layers.structures:
        built.add("structures")
    return built
