"""Stage progress and cooperative cancellation for long pipeline runs.

The pipeline calls :func:`stage` when it enters a stage and iterates heavy
loops through :func:`items`.  Both are no-ops unless a :class:`Reporter` is
active in the current context (see :func:`reporting`), so synchronous callers
and tests pay nothing.  Each call also checks for cancellation and raises
:class:`JobCancelled`, which unwinds the run between two units of work.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterable, Iterator, TypeVar

T = TypeVar("T")

# Stage ids, labels and relative weights for the overall progress fraction.
# Weights are rough shares of wall time on a typical urban patch; the export
# stats record real per-stage timings so they can be recalibrated.
STAGES: dict[str, tuple[tuple[str, str, float], ...]] = {
    "extract": (
        ("osm", "Map data", 0.45),
        ("dem", "Elevation", 0.35),
        ("prepare", "Classifying features", 0.12),
        ("buildings", "Buildings", 0.05),
        ("landcover", "Land cover", 0.03),
    ),
    "export": (
        ("osm", "Map data", 0.08),
        ("dem", "Elevation", 0.07),
        ("prepare", "Classifying features", 0.03),
        ("landcover", "Land cover", 0.03),
        ("terrain", "Terrain & water", 0.27),
        ("bridges", "Bridges & tunnels", 0.10),
        ("buildings", "Buildings", 0.25),
        ("details", "Rail, walls & structures", 0.05),
        ("assembly", "Assembly & validation", 0.06),
        ("finishing", "Shape, frame & tiles", 0.04),
        ("write", "Writing file", 0.04),
    ),
}


class JobCancelled(BaseException):
    """Raised inside a run when its job has been cancelled.

    A ``BaseException``, like ``KeyboardInterrupt``: the pipeline's
    ``except Exception`` fallbacks must not swallow it.
    """


class Reporter:
    """Thread-safe progress state for one run."""

    def __init__(self, kind: str):
        self.kind = kind
        self._stages = STAGES[kind]
        self._index = {sid: i for i, (sid, _l, _w) in enumerate(self._stages)}
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.current: str | None = None
        self.done: int | None = None
        self.total: int | None = None
        self.started: dict[str, float] = {}
        self.durations: dict[str, float] = {}
        self.cached: set[str] = set()

    # -- control -------------------------------------------------------
    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def check(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled()

    # -- reporting -----------------------------------------------------
    def stage(self, stage_id: str, *, cached: bool = False) -> None:
        self.check()
        if stage_id not in self._index:
            return
        now = time.monotonic()
        with self._lock:
            if self.current is not None and self.current not in self.durations:
                self.durations[self.current] = now - self.started[self.current]
            # Stages skipped by the run count as finished instantly.
            for sid, _label, _weight in self._stages[: self._index[stage_id]]:
                self.started.setdefault(sid, now)
                self.durations.setdefault(sid, 0.0)
            self.current = stage_id
            self.started[stage_id] = now
            self.done = self.total = None
            if cached:
                self.cached.add(stage_id)

    def step(self, done: int, total: int) -> None:
        self.check()
        with self._lock:
            self.done, self.total = done, total

    def finish(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self.current is not None and self.current not in self.durations:
                self.durations[self.current] = now - self.started[self.current]
            for sid, _label, _weight in self._stages:
                self.durations.setdefault(sid, 0.0)
            self.current = None
            self.done = self.total = None

    def snapshot(self) -> dict:
        """JSON-ready view: per-stage status and the overall fraction."""
        now = time.monotonic()
        with self._lock:
            stages = []
            fraction = 0.0
            for sid, label, weight in self._stages:
                entry = {"id": sid, "label": label}
                if sid in self.durations:
                    entry["status"] = "done"
                    entry["seconds"] = round(self.durations[sid], 2)
                    fraction += weight
                elif sid == self.current:
                    entry["status"] = "running"
                    entry["seconds"] = round(now - self.started[sid], 2)
                    if self.total:
                        entry["done"], entry["total"] = self.done, self.total
                        fraction += weight * min(1.0, self.done / self.total)
                else:
                    entry["status"] = "pending"
                if sid in self.cached:
                    entry["cached"] = True
                stages.append(entry)
            total_weight = sum(w for _s, _l, w in self._stages)
            return {
                "stage": self.current,
                "progress": round(min(1.0, fraction / total_weight), 4),
                "stages": stages,
            }

    def timings(self) -> dict[str, float]:
        with self._lock:
            return {sid: round(d, 3) for sid, d in self.durations.items()}


_current: ContextVar[Reporter | None] = ContextVar("printpatch_progress", default=None)


@contextmanager
def reporting(reporter: Reporter):
    token = _current.set(reporter)
    try:
        yield reporter
    finally:
        _current.reset(token)


def current() -> Reporter | None:
    return _current.get()


def stage(stage_id: str, *, cached: bool = False) -> None:
    reporter = _current.get()
    if reporter is not None:
        reporter.stage(stage_id, cached=cached)


def checkpoint() -> None:
    reporter = _current.get()
    if reporter is not None:
        reporter.check()


def items(values: Iterable[T], every: int = 1) -> Iterator[T]:
    """Iterate ``values`` reporting ``done/total`` for the current stage."""
    reporter = _current.get()
    if reporter is None:
        yield from values
        return
    seq = values if hasattr(values, "__len__") else list(values)
    total = len(seq)  # type: ignore[arg-type]
    reporter.step(0, total)
    for index, value in enumerate(seq):
        yield value
        if (index + 1) % every == 0 or index + 1 == total:
            reporter.step(index + 1, total)
