"""In-process background jobs for the long extract and export runs.

A job runs one pipeline function on a worker thread with a progress
:class:`~app.services.progress.Reporter` active.  Clients poll its status and
may cancel it.  A cancelled job reports ``cancelled`` at once and gives its
worker slot to the next queued job.  Its thread is interrupted: it raises
:class:`JobCancelled` at its next Python instruction, so only a single long
call into native code (a mesh boolean, a triangulation) delays the stop until
it returns.  (An interrupt that lands in an object finalizer is swallowed
there; the run then stops at its next progress checkpoint.)  Whatever the run
returns after a cancel is dropped.  Jobs live in
memory only and are pruned after ``_RETENTION_S``.

A page that is reloaded picks its job up again by polling it.  A job no
client has polled for ``_ORPHAN_S`` (its page was closed) is cancelled when
another job is submitted or polled, so it stops holding a worker.  Browsers
poll a background tab's job at least once a minute, so a tab that is only
hidden keeps its job.
"""
from __future__ import annotations

import ctypes
import logging
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable

from fastapi import HTTPException

from .services.progress import JobCancelled, Reporter, reporting

logger = logging.getLogger("printpatch.jobs")

_RETENTION_S = 3600.0
_ORPHAN_S = 180.0


def _raise_in(thread_id: int, exc: type[BaseException] | None) -> None:
    """Make ``thread_id`` raise ``exc`` at its next Python instruction, or
    drop the one still pending there (``None``)."""
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id),
        ctypes.py_object(exc) if exc is not None else ctypes.py_object())


class Job:
    def __init__(self, kind: str):
        self.id = uuid.uuid4().hex[:16]
        self.kind = kind
        self.status = "queued"
        self.reporter = Reporter(kind)
        self.created = time.time()
        self.seen = self.created  # last time a client asked for it
        self.started: float | None = None
        self.finished: float | None = None
        self.result: Any = None
        self.error: dict | None = None
        # The worker thread while it runs the pipeline, and the lock that
        # keeps an interrupt from reaching it once it has left the pipeline.
        self.thread: int | None = None
        self.guard = threading.Lock()

    def interrupt(self) -> None:
        """Cancel the run, stopping its thread at its next instruction."""
        with self.guard:
            if self.reporter.cancelled:
                return  # interrupted once already: a second could land later
            self.reporter.cancel()
            if self.thread is not None:
                _raise_in(self.thread, JobCancelled)

    def to_dict(self) -> dict:
        elapsed = None
        if self.started is not None:
            elapsed = round((self.finished or time.time()) - self.started, 2)
        body = {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "elapsed_s": elapsed,
            **self.reporter.snapshot(),
        }
        if self.status == "done":
            body["progress"] = 1.0
            body["result"] = self.result
        if self.error is not None:
            body["error"] = self.error
        return body


class JobManager:
    def __init__(self, workers: int = 2):
        self._workers = workers
        self._active = 0  # jobs holding a worker slot
        self._queue: deque[tuple[Job, Callable[[], Any]]] = deque()
        self._slots: set[str] = set()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[], Any]) -> Job:
        job = Job(kind)
        with self._lock:
            self._prune()
            self._jobs[job.id] = job
            self._queue.append((job, fn))
            self._dispatch()
        return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.seen = time.time()
            self._prune()
        if job is None:
            raise HTTPException(404, "unknown job")
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        with self._lock:
            self._cancel(job)
        return job

    def _cancel(self, job: Job) -> None:
        """Cancel under ``self._lock``; a running thread is interrupted."""
        job.interrupt()
        if job.status in ("queued", "running"):
            job.status = "cancelled"
            job.finished = time.time()
        self._release(job)

    def shutdown(self) -> None:
        with self._lock:
            self._queue.clear()
            for job in self._jobs.values():
                job.interrupt()

    def _dispatch(self) -> None:
        """Start queued jobs while slots are free (under ``self._lock``)."""
        while self._active < self._workers and self._queue:
            job, fn = self._queue.popleft()
            if job.reporter.cancelled:
                continue
            self._active += 1
            self._slots.add(job.id)
            job.status = "running"
            job.started = time.time()
            threading.Thread(target=self._run, args=(job, fn), daemon=True,
                             name=f"pp-job-{job.id}").start()

    def _release(self, job: Job) -> None:
        """Free the job's slot, if it holds one (under ``self._lock``)."""
        if job.id in self._slots:
            self._slots.discard(job.id)
            self._active -= 1
            self._dispatch()

    def _run(self, job: Job, fn: Callable[[], Any]) -> None:
        status, result, error = "done", None, None
        try:
            try:
                with job.guard:
                    if job.reporter.cancelled:
                        raise JobCancelled()
                    job.thread = threading.get_ident()
                with reporting(job.reporter):
                    result = fn()
                job.reporter.finish()
            finally:
                # From here on nothing can interrupt this thread; drop an
                # interrupt sent while the run was ending, before it lands.
                with job.guard:
                    job.thread = None
                    _raise_in(threading.get_ident(), None)
        except JobCancelled:
            status = "cancelled"
        except HTTPException as exc:
            status = "failed"
            error = {"status_code": exc.status_code, "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - reported to the client
            if not job.reporter.cancelled:
                logger.exception("job %s (%s) failed", job.id, job.kind)
            status = "failed"
            error = {"status_code": 500, "detail": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            if job.status == "running":  # not cancelled meanwhile
                job.result, job.error, job.status = result, error, status
                job.finished = time.time()
            self._release(job)

    def _prune(self) -> None:
        now = time.time()
        for job_id in [jid for jid, j in self._jobs.items()
                       if j.finished is not None and j.finished < now - _RETENTION_S]:
            del self._jobs[job_id]
        for job in self._jobs.values():
            if (job.status in ("queued", "running") and not job.reporter.cancelled
                    and job.seen < now - _ORPHAN_S):
                logger.info("job %s (%s): no client for %.0f s, cancelled",
                            job.id, job.kind, now - job.seen)
                self._cancel(job)
