"""Parse OpenStreetMap measurements into metric values."""
from __future__ import annotations

import math
import re
from typing import Any


_NUMBER = r"(\d+(?:\.\d+)?)"
_SIMPLE_LENGTH_RE = re.compile(
    rf"^\s*{_NUMBER}\s*(m|metres?|meters?|cm|mm|km|ft|feet|foot|in|inches?|inch|['\"])?\s*$",
    re.IGNORECASE,
)
_FEET_INCHES_RE = re.compile(
    rf"^\s*{_NUMBER}\s*(?:ft|feet|foot|')\s*"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:in|inches?|inch|\"))?\s*$",
    re.IGNORECASE,
)


def parse_osm_length(value: Any) -> float | None:
    """Return an OSM length in metres, or `None` when it is not unambiguous.

    OSM length values default to metres. Common explicit metric units and
    imperial feet/inches are accepted. Lists, ranges, locale decimal commas,
    non-finite values, and non-positive lengths are deliberately rejected.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None

    text = str(value).strip()
    if not text or any(separator in text for separator in (";", ",", "..")):
        return None

    feet_inches = _FEET_INCHES_RE.fullmatch(text)
    if feet_inches:
        feet = float(feet_inches.group(1))
        inches = float(feet_inches.group(2) or 0.0)
        result = feet * 0.3048 + inches * 0.0254
        return result if result > 0 else None

    match = _SIMPLE_LENGTH_RE.fullmatch(text)
    if not match:
        return None
    result = float(match.group(1))
    unit = (match.group(2) or "m").lower()
    factor = {
        "m": 1.0,
        "metre": 1.0,
        "metres": 1.0,
        "meter": 1.0,
        "meters": 1.0,
        "cm": 0.01,
        "mm": 0.001,
        "km": 1000.0,
        "ft": 0.3048,
        "foot": 0.3048,
        "feet": 0.3048,
        "'": 0.3048,
        "in": 0.0254,
        "inch": 0.0254,
        "inches": 0.0254,
        '"': 0.0254,
    }[unit]
    result *= factor
    return result if math.isfinite(result) and result > 0 else None


def parse_osm_gauge(value: Any) -> float | None:
    """Return an OSM railway gauge in metres.

    Unlike general OSM length values, an unqualified gauge value is in
    millimetres. Explicitly unit-qualified values use the normal length
    parser. Multiple gauges and other ambiguous values are rejected.
    """
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not text or any(separator in text for separator in (";", ",", "..")):
        return None
    if re.fullmatch(_NUMBER, text):
        gauge = float(text) / 1000.0
    else:
        gauge = parse_osm_length(text)
    return gauge if gauge is not None and 0.2 <= gauge <= 4.0 else None
