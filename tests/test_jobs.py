"""Background jobs: progress stages, cancellation and the mesh cache."""
import threading
import time

import numpy as np
import pytest
from fastapi import HTTPException

import app.main as main
from app.jobs import JobManager
from app.services import progress
from app.services.progress import JobCancelled, Reporter, reporting
from tests.helpers import API_PATCH


def _wait(client, job_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in {"done", "failed", "cancelled"}:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


def test_reporter_tracks_stages_and_fraction():
    reporter = Reporter("export")
    with reporting(reporter):
        progress.stage("osm")
        progress.stage("terrain")  # skips dem/prepare
        for _ in progress.items(range(4)):
            pass
    snap = reporter.snapshot()
    by_id = {s["id"]: s for s in snap["stages"]}
    assert by_id["osm"]["status"] == by_id["dem"]["status"] == "done"
    assert by_id["terrain"]["status"] == "running"
    assert (by_id["terrain"]["done"], by_id["terrain"]["total"]) == (4, 4)
    assert by_id["write"]["status"] == "pending"
    assert 0.4 < snap["progress"] < 0.6
    reporter.finish()
    assert reporter.snapshot()["progress"] == 1.0


def test_progress_calls_are_noops_without_reporter():
    progress.stage("osm")
    progress.checkpoint()
    assert list(progress.items([1, 2, 3])) == [1, 2, 3]


def test_cancel_stops_at_next_step():
    reporter = Reporter("export")
    seen = []
    with pytest.raises(JobCancelled), reporting(reporter):
        for value in progress.items(range(10)):
            seen.append(value)
            if value == 2:
                reporter.cancel()
    assert seen == [0, 1, 2]


def test_job_manager_runs_cancels_and_reports_errors():
    manager = JobManager(workers=1)
    gate = threading.Event()

    def slow():
        progress.stage("osm")
        while not gate.is_set():
            progress.checkpoint()
            time.sleep(0.005)
        return {"ok": True}

    running = manager.submit("extract", slow)
    queued = manager.submit("extract", lambda: {"never": True})
    manager.cancel(queued.id)
    assert queued.to_dict()["status"] == "cancelled"
    manager.cancel(running.id)
    for _ in range(200):
        if running.status == "cancelled":
            break
        time.sleep(0.01)
    assert running.status == "cancelled"

    def fails():
        raise HTTPException(503, "OSM unavailable")

    failed = manager.submit("extract", fails)
    for _ in range(200):
        if failed.status == "failed":
            break
        time.sleep(0.01)
    assert failed.to_dict()["error"] == {"status_code": 503, "detail": "OSM unavailable"}
    manager.shutdown()


def test_export_job_reports_stages_and_result(client):
    started = client.post("/jobs/export", json={**API_PATCH, "format": "stl"})
    assert started.status_code == 200, started.text
    body = _wait(client, started.json()["job_id"])
    assert body["status"] == "done", body
    assert body["progress"] == 1.0
    assert [s["id"] for s in body["stages"]][:3] == ["osm", "dem", "prepare"]
    assert all(s["status"] == "done" for s in body["stages"])
    result = body["result"]
    assert result["download_url"].endswith(".stl")
    assert result["stats"]["mesh_cache_hit"] is False
    assert set(result["stats"]["build_timings_s"]) >= {"osm", "terrain", "buildings"}
    assert client.get(result["download_url"]).status_code == 200


def test_second_format_reuses_cached_mesh(client):
    first = _wait(client, client.post(
        "/jobs/export", json={**API_PATCH, "format": "stl"}).json()["job_id"])
    second = _wait(client, client.post(
        "/jobs/export", json={**API_PATCH, "format": "3mf"}).json()["job_id"])
    assert first["result"]["stats"]["mesh_cache_hit"] is False
    assert second["result"]["stats"]["mesh_cache_hit"] is True
    assert second["result"]["filename"].endswith(".3mf")
    cached = {s["id"]: s for s in second["stages"]}
    assert cached["assembly"].get("cached") is True
    assert cached["finishing"].get("cached") is True


def test_extract_job_returns_extract_body(client):
    body = _wait(client, client.post("/jobs/extract", json=API_PATCH).json()["job_id"])
    assert body["status"] == "done", body
    assert body["result"]["stats"]["buildings"] == 1
    assert body["result"]["dem_points"]


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404
    assert client.delete("/jobs/nope").status_code == 404


def test_cancelled_export_job(client, monkeypatch):
    entered = threading.Event()
    real = main.build_full_mesh

    def slow_build(*args, **kwargs):
        entered.set()
        for _ in range(500):
            progress.checkpoint()
            time.sleep(0.01)
        return real(*args, **kwargs)

    monkeypatch.setattr(main, "build_full_mesh", slow_build)
    job_id = client.post("/jobs/export", json={**API_PATCH, "format": "stl"}).json()["job_id"]
    assert entered.wait(10)
    client.delete(f"/jobs/{job_id}")
    body = _wait(client, job_id)
    assert body["status"] == "cancelled"
    assert "result" not in body or body["result"] is None


def test_exported_model_mesh_is_served_for_the_viewer(client):
    body = _wait(client, client.post("/jobs/export", json={**API_PATCH, "format": "stl"}).json()["job_id"])
    key = body["result"]["stats"]["model_key"]
    data = client.get(f"/models/{key}/mesh.bin").content
    assert data[:4] == b"PPM1"
    n_vertices, n_faces = np.frombuffer(data[4:12], dtype="<u4")
    assert len(data) == 12 + n_vertices * 12 + n_faces * 12 + n_faces * 3
    assert client.get("/models/" + "0" * 64 + "/mesh.bin").status_code == 404
    assert client.get("/models/nope/mesh.bin").status_code == 404


def _export(client, **extra):
    body = _wait(client, client.post(
        "/jobs/export", json={**API_PATCH, "format": "stl", **extra}).json()["job_id"])
    assert body["status"] == "done", body
    return body


def test_a_new_title_or_frame_only_finishes_the_model_again(client):
    from app.render_profiles import resolve_profile
    profile = resolve_profile(None).model_dump(mode="json")
    first = _export(client, profile=profile)
    framed = {**profile, "name": "Framed", "labels": {**profile["labels"], "frame_width_mm": 3.0,
                                                      "title": True}}
    second = _export(client, profile=framed, title="Westminster")

    stats = second["result"]["stats"]
    assert first["result"]["stats"]["model_cache_hit"] is False
    assert stats["mesh_cache_hit"] is False and stats["model_cache_hit"] is True
    assert stats["finishing"]["labels"] == {"band_mm": stats["finishing"]["labels"]["band_mm"],
                                            "frame_mm": 3.0, "lines": 1}
    assert stats["effective_profile"]["labels"]["frame_width_mm"] == 3.0
    assert stats["model_size_mm"][0] > first["result"]["stats"]["model_size_mm"][0] + 5
    stages = {s["id"]: s for s in second["stages"]}
    assert stages["assembly"].get("cached") is True
    assert not stages["finishing"].get("cached")


def test_a_build_setting_builds_the_model_again(client):
    from app.render_profiles import resolve_profile
    profile = resolve_profile(None).model_dump(mode="json")
    _export(client, profile=profile)
    deeper = {**profile, "relief": {**profile["relief"], "road_recess_mm": 0.8}}
    assert _export(client, profile=deeper)["result"]["stats"]["model_cache_hit"] is False


def test_a_job_no_client_polls_is_cancelled_for_the_next_one(monkeypatch):
    import app.jobs as jobs
    manager = JobManager(workers=1)

    def endless():
        progress.stage("osm")
        while True:
            progress.checkpoint()
            time.sleep(0.005)

    watched = manager.submit("export", endless)
    orphan = manager.submit("export", endless)  # queued behind the first
    later = time.time() + jobs._ORPHAN_S + 1
    orphan.seen = watched.seen = time.time() - jobs._ORPHAN_S - 1
    monkeypatch.setattr(jobs.time, "time", lambda: later)
    manager.get(watched.id)  # its page is still open (and prunes)
    assert orphan.status == "cancelled"
    assert watched.status == "running" and not watched.reporter.cancelled

    monkeypatch.undo()
    watched.seen = time.time() - jobs._ORPHAN_S - 1
    manager.submit("extract", lambda: {"ok": True})
    for _ in range(200):
        if watched.status == "cancelled":
            break
        time.sleep(0.01)
    assert watched.status == "cancelled"
    manager.shutdown()


def _until(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)
    return condition()


def test_cancel_interrupts_python_code_with_no_checkpoint():
    manager = JobManager(workers=1)
    started, stopped, swallowed = threading.Event(), threading.Event(), []

    def busy():  # pure Python work behind a broad fallback, never checking
        progress.stage("osm")
        started.set()
        try:
            while True:
                try:
                    sum(range(1000))
                except Exception as exc:  # noqa: BLE001
                    swallowed.append(exc)
        finally:
            stopped.set()

    job = manager.submit("export", busy)
    assert started.wait(2)
    manager.cancel(job.id)
    assert job.status == "cancelled"
    assert stopped.wait(1) and not swallowed
    manager.shutdown()


def test_cancel_frees_the_worker_while_native_code_runs():
    manager = JobManager(workers=1)
    release, unwound = threading.Event(), threading.Event()

    def stuck():  # one long native call: the interrupt lands when it returns
        progress.stage("osm")
        try:
            release.wait(5)
            return {"late": True}
        finally:
            unwound.set()

    running = manager.submit("export", stuck)
    nxt = manager.submit("export", lambda: {"ok": True})
    assert nxt.status == "queued"
    assert _until(lambda: running.thread is not None)
    manager.cancel(running.id)
    assert running.status == "cancelled"
    assert _until(lambda: nxt.status == "done") and nxt.result == {"ok": True}
    assert not unwound.is_set()  # the cancelled run is still in its call
    release.set()
    assert unwound.wait(5)
    assert _until(lambda: running.thread is None)
    assert running.status == "cancelled" and running.result is None
    manager.shutdown()


def test_an_interrupt_never_reaches_a_finished_run(monkeypatch):
    import gc
    gc.collect()  # other tests' garbage: its finalizers would swallow interrupts
    escaped = []
    monkeypatch.setattr(threading, "excepthook", escaped.append)
    manager = JobManager(workers=1)
    for _ in range(300):  # cancel races the end of a quick run
        job = manager.submit("extract", lambda: sum(range(2000)))
        manager.cancel(job.id)
        assert _until(lambda: job.thread is None and job.id not in manager._slots)
    after = manager.submit("extract", lambda: {"ok": True})
    assert _until(lambda: after.status == "done")
    assert not escaped
    manager.shutdown()
