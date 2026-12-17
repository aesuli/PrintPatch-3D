"""Geometry errors the build recovers from.

Shapely and manifold reject some inputs (self-intersecting rings, non-manifold
unions). The build catches those errors and drops the feature or falls back to
a simpler method; each place that does so calls :func:`record`, so the export
stats say what was lost instead of a feature vanishing without a trace.

Recording is per build: :func:`recording` collects into a fresh
:class:`GeometryErrors` for the code it wraps (a context variable, so the
helpers need no extra argument). Outside it, :func:`record` only logs.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

#: A feature or a piece of the model was left out.
DROPPED = "dropped"
#: A simpler method ran instead; the model is complete but may be less exact.
FALLBACK = "fallback"

MAX_EXAMPLES = 20

_current: ContextVar[GeometryErrors | None] = ContextVar("geometry_errors", default=None)


def feature_ref(feature: Any) -> str | None:
    """``way/123`` for a scene feature, a GeoJSON feature or an OSM element."""
    if feature is None:
        return None
    scene_id = getattr(feature, "scene_id", None)
    if scene_id:
        return str(scene_id)
    if isinstance(feature, dict):
        props = feature.get("properties")
        if isinstance(props, dict) and props.get("osm_id") is not None:
            return f"{props.get('osm_type', 'feature')}/{props['osm_id']}"
        if feature.get("id") is not None:
            return f"{feature.get('type', 'feature')}/{feature['id']}"
    return None


class GeometryErrors:
    """Counts per stage and outcome, with the first few examples."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = {}
        self.examples: list[dict[str, Any]] = []
        self._seen: set[tuple[str, str | None, str]] = set()

    def add(self, stage: str, outcome: str, reason: str, feature: str | None) -> None:
        key = (stage, feature, reason)
        # The same broken geometry fails in every helper that reads it, and
        # some steps run more than once: count each failure once per stage
        # (GEOS reasons name the coordinates, so they tell places apart).
        if key in self._seen:
            return
        self._seen.add(key)
        self.counts[(stage, outcome)] = self.counts.get((stage, outcome), 0) + 1
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append(
                {"stage": stage, "outcome": outcome, "feature": feature, "reason": reason})

    def report(self) -> dict[str, Any]:
        by_stage: dict[str, dict[str, int]] = {}
        for (stage, outcome), count in sorted(self.counts.items()):
            by_stage.setdefault(stage, {DROPPED: 0, FALLBACK: 0})[outcome] += count
        return {
            DROPPED: sum(c for (_, o), c in self.counts.items() if o == DROPPED),
            FALLBACK: sum(c for (_, o), c in self.counts.items() if o == FALLBACK),
            "by_stage": by_stage,
            "examples": list(self.examples),
        }


def empty_report() -> dict[str, Any]:
    return GeometryErrors().report()


def merge_reports(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Two reports as one (the model build's and the finishing step's)."""
    by_stage = {stage: dict(counts) for stage, counts in first["by_stage"].items()}
    for stage, counts in second["by_stage"].items():
        into = by_stage.setdefault(stage, {DROPPED: 0, FALLBACK: 0})
        for outcome, count in counts.items():
            into[outcome] = into.get(outcome, 0) + count
    return {
        DROPPED: first[DROPPED] + second[DROPPED],
        FALLBACK: first[FALLBACK] + second[FALLBACK],
        "by_stage": by_stage,
        "examples": (first["examples"] + second["examples"])[:MAX_EXAMPLES],
    }


@contextmanager
def recording() -> Iterator[GeometryErrors]:
    errors = GeometryErrors()
    token = _current.set(errors)
    try:
        yield errors
    finally:
        _current.reset(token)


def record(stage: str, error: BaseException, feature: Any = None, *,
           outcome: str = DROPPED) -> None:
    """Note an error the caller recovers from; ``outcome`` says how."""
    ref = feature_ref(feature)
    reason = f"{type(error).__name__}: {error}"[:200]
    logger.debug("geometry error in %s (%s, %s): %s", stage, outcome, ref, reason)
    errors = _current.get()
    if errors is not None:
        errors.add(stage, outcome, reason, ref)
