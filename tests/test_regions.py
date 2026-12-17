"""Regions: catalogue, downloads, processing, removal (no network)."""
from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("osmium")

from app.services import regions as regions_module  # noqa: E402
from app.services.osm import OSMSource  # noqa: E402
from app.services.osm_store import import_pbf  # noqa: E402
from app.services.regions import RegionError, RegionManager, tiles_for_geometry  # noqa: E402
from tests.test_osm_store import _OSM  # noqa: E402

_ALL = ("buildings", "roads", "water", "landuse", "railways", "structures", "places")
_CATALOGUE_URL = "https://catalogue.test/index-v1.json"
_TILE_URL = "https://tiles.test/{lat}/{name}.hgt.gz"


def _feature(region_id, parent, west, south, east, north):
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {"type": "Feature",
            "properties": {"id": region_id, "name": region_id.title(), "parent": parent,
                           "urls": {"pbf": f"https://extracts.test/{region_id}.osm.pbf"}},
            "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]}}


_CATALOGUE = {"features": [
    _feature("testland", None, 10.0, 45.0, 11.5, 45.5),   # N45E010, N45E011
    _feature("sub", "testland", 10.0, 45.0, 10.5, 45.5),  # N45E010
    _feature("neighbour", None, 11.2, 45.2, 12.5, 45.5),  # N45E011, N45E012
]}
_PBF = b"x" * 5000  # what the fake extract download returns
_TILE = np.full((5, 5), 7, dtype=">i2").tobytes()


class _Response:
    def __init__(self, status=200, body=b"", headers=None, chunks=None):
        self.status_code = status
        self.content = body
        self.headers = headers or {}
        self._chunks = chunks
        import io
        self.raw = io.BytesIO(body)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return json.loads(self.content)

    def iter_content(self, size):
        if self._chunks is not None:
            yield from self._chunks()
            return
        for start in range(0, len(self.content), size):
            yield self.content[start:start + size]


class _Session:
    """Answers the catalogue, extract and tile URLs; records requests."""

    def __init__(self):
        self.headers: dict = {}
        self.requests: list[tuple[str, dict]] = []
        self.missing_tiles = {"N45E012"}
        self.pbf_chunks = None
        self.fail_pbf = False

    def head(self, url, **kw):
        return _Response(headers={"Content-Length": str(len(_PBF)),
                                  "Last-Modified": "Mon, 07 Dec 2026 20:00:00 GMT"})

    def get(self, url, headers=None, **kw):
        self.requests.append((url, dict(headers or {})))
        if url == _CATALOGUE_URL:
            return _Response(body=json.dumps(_CATALOGUE).encode())
        if url.startswith("https://extracts.test/"):
            if self.fail_pbf:
                return _Response(status=503)
            offset = int((headers or {}).get("Range", "bytes=0-")[6:-1] or 0)
            body = _PBF[offset:]
            return _Response(status=206 if offset else 200, body=body,
                             headers={"Content-Length": str(len(body)),
                                      "Last-Modified": "Sun, 06 Dec 2026 20:00:00 GMT"},
                             chunks=self.pbf_chunks)
        if url.startswith("https://tiles.test/"):
            name = url.rsplit("/", 1)[1].split(".")[0]
            if name in self.missing_tiles:
                return _Response(status=404)
            return _Response(body=gzip.compress(_TILE))
        raise AssertionError(url)


@pytest.fixture()
def fake_import(monkeypatch, tmp_path):
    """Processing imports the test extract (XML) whatever was downloaded."""
    source = tmp_path / "extract.osm"
    source.write_text(_OSM)

    def run(pbf, out, rules, work, **kw):
        assert Path(pbf).read_bytes() == _PBF
        return import_pbf(source, out, rules, work, **kw)

    monkeypatch.setattr(regions_module, "import_pbf", run)


def _manager(tmp_path, session=None, **kw) -> RegionManager:
    return RegionManager(tmp_path / "regions", tmp_path / "dem",
                         catalogue_url=_CATALOGUE_URL, tile_url=_TILE_URL,
                         rules=OSMSource._query_rules(None, _ALL),
                         session=session or _Session(), **kw)


def _wait(manager, region_id, states=("ready", "failed", "paused"), timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        manifest = manager.regions.get(region_id)
        if manifest is None:
            return None
        job = manifest.get("job")
        state = job["phase"] if job else "ready"
        if state in states:
            return state
        time.sleep(0.02)
    raise AssertionError(f"{region_id} still {manager.regions[region_id].get('job')}")


@pytest.mark.parametrize(("lat", "lon", "expected"), [
    (41, 12, "N41E012"), (-1, -1, "S01W001"), (0, 0, "N00E000"), (-12, -170, "S12W170")])
def test_tile_names(lat, lon, expected):
    from app.services.dem import tile_name
    assert tile_name(lat, lon) == expected


def test_tiles_are_the_ones_the_polygon_touches():
    from shapely.geometry import box
    assert tiles_for_geometry(box(10.2, 44.8, 11.5, 45.5)) == [
        "N44E010", "N44E011", "N45E010", "N45E011"]
    assert tiles_for_geometry(box(-0.5, -0.5, 0.5, 0.5)) == [
        "S01W001", "S01E000", "N00W001", "N00E000"]


def test_a_region_installs_and_serves_osm_and_terrain(tmp_path, fake_import):
    manager = _manager(tmp_path)
    assert manager.view()["first_run"] is True

    manager.add("testland")
    assert _wait(manager, "testland") == "ready"

    manifest = json.loads((tmp_path / "regions" / "testland" / "manifest.json").read_text())
    assert manifest["installed"]["osm_date"] == "2026-12-06T20:00:00Z"
    assert manifest["job"] is None
    assert sorted(p.name for p in (tmp_path / "dem").iterdir()) == ["N45E010.hgt", "N45E011.hgt"]
    assert not (tmp_path / "regions" / "testland" / "work").exists()

    stores = manager.stores_for((10.0, 45.0, 10.01, 45.01))
    assert [region for region, _store in stores] == ["testland"]
    assert manager.stores_for((20.0, 45.0, 20.01, 45.01)) == []
    assert manager.coverage_of((11.4, 45.0, 11.6, 45.1)) == pytest.approx(0.5)
    assert manager.fingerprint().startswith("testland@")

    view = manager.view()
    region = view["regions"][0]
    assert view["first_run"] is False
    assert region["state"] == "ready"
    assert region["tiles"] == region["tiles_on_disk"] == 2
    assert region["update_available"] is True  # Geofabrik has 7 Dec, we have 6 Dec
    assert view["disk"]["osm"] > 0 and view["disk"]["dem"] == 2 * len(_TILE)
    assert view["disk"]["reserved"] == 0


def test_osm_source_reads_an_installed_region(tmp_path, fake_import):
    from app.cache import TTLCache
    from app.services.geo import BBoxMetrics

    manager = _manager(tmp_path)
    manager.add("testland")
    _wait(manager, "testland")
    osm = OSMSource(TTLCache(tmp_path / "kv.sqlite"), manager)
    result = osm.query(BBoxMetrics.from_bbox(10.0, 45.0, 10.01, 45.01), ("buildings",))
    assert [f["properties"]["osm_id"] for f in result["features"]] == [10]
    assert result["diagnostics"]["coverage"] == pytest.approx(1.0)


def test_sub_regions_and_parents_of_your_regions_are_refused(tmp_path, fake_import):
    manager = _manager(tmp_path)
    manager.add("testland")
    _wait(manager, "testland")
    with pytest.raises(RegionError, match="Inside Testland"):
        manager.add("sub")
    manager.remove("testland")
    manager.add("sub")
    _wait(manager, "sub")
    with pytest.raises(RegionError, match="remove it first"):
        manager.add("testland")
    assert manager.estimate("testland")["conflict"].startswith("Contains Sub")


def test_a_region_that_would_fill_the_disk_is_refused(tmp_path, fake_import):
    manager = _manager(tmp_path, default_margin_bytes=10**18)
    estimate = manager.estimate("testland")
    assert estimate["fits"] is False and "must stay free" in estimate["fit_message"]
    with pytest.raises(RegionError, match="must stay free"):
        manager.add("testland")
    assert manager.regions == {}


def test_estimate_counts_tiles_already_on_disk(tmp_path, fake_import):
    manager = _manager(tmp_path)
    manager.add("testland")
    _wait(manager, "testland")
    estimate = manager.estimate("neighbour")
    assert (estimate["tiles"], estimate["tiles_new"], estimate["tiles_shared"]) == (2, 1, 1)
    assert estimate["osm_bytes"] == len(_PBF)
    assert estimate["dem_bytes"] == regions_module.TILE_BYTES


def test_removing_keeps_the_tiles_another_region_needs(tmp_path, fake_import):
    session = _Session()
    manager = _manager(tmp_path, session)
    manager.add("testland")
    _wait(manager, "testland")
    manager.add("neighbour")
    _wait(manager, "neighbour")
    assert (tmp_path / "dem" / "N45E012.none").exists()  # the source has no such tile
    assert manager.view()["regions"][0]["tiles_kept_on_remove"] == 1

    result = manager.remove("testland")

    assert result["freed_bytes"] > len(_TILE)
    assert not (tmp_path / "regions" / "testland").exists()
    assert sorted(p.name for p in (tmp_path / "dem").iterdir()) == ["N45E011.hgt", "N45E012.none"]
    assert [r for r, _s in manager.stores_for((10.0, 45.0, 13.0, 46.0))] == ["neighbour"]


def test_unused_tiles_can_be_deleted(tmp_path):
    manager = _manager(tmp_path)
    (tmp_path / "dem" / "N10E010.hgt").write_bytes(_TILE)
    assert manager.disk()["dem_unused_tiles"] == 1
    assert manager.delete_unused_tiles() == {"freed_bytes": len(_TILE), "tiles": 1}
    assert not (tmp_path / "dem" / "N10E010.hgt").exists()


def _blocking_chunks(release: threading.Event):
    def chunks():
        yield _PBF[:1000]
        release.wait(10)
        yield _PBF[1000:]
    return chunks


def test_cancelling_an_install_leaves_no_trace(tmp_path, fake_import):
    session = _Session()
    release = threading.Event()
    session.pbf_chunks = _blocking_chunks(release)
    manager = _manager(tmp_path, session)
    manager.add("testland")
    _wait(manager, "testland", states=("downloading",))
    time.sleep(0.2)
    manager.cancel("testland")
    release.set()
    deadline = time.time() + 10
    while "testland" in manager.regions and time.time() < deadline:
        time.sleep(0.02)
    assert manager.regions == {}
    assert not (tmp_path / "regions" / "testland").exists()
    assert list((tmp_path / "dem").glob("*.hgt")) == []


def test_a_failed_download_can_be_retried(tmp_path, fake_import):
    session = _Session()
    session.fail_pbf = True
    manager = _manager(tmp_path, session)
    manager.add("testland")
    assert _wait(manager, "testland") == "failed"
    job = manager.view()["regions"][0]["job"]
    assert job["error"]["in"] == "download" and "503" in job["error"]["message"]

    session.fail_pbf = False
    manager.retry("testland")
    assert _wait(manager, "testland") == "ready"


def test_a_restart_resumes_the_download_where_it_stopped(tmp_path, fake_import):
    session = _Session()
    release = threading.Event()
    session.pbf_chunks = _blocking_chunks(release)
    manager = _manager(tmp_path, session)
    manager.add("testland")
    _wait(manager, "testland", states=("downloading",))
    deadline = time.time() + 5
    part = tmp_path / "regions" / "testland" / "work" / "extract.osm.pbf.part"
    while (not part.exists() or part.stat().st_size < 1000) and time.time() < deadline:
        time.sleep(0.02)
    for control in list(manager._jobs.values()):
        control.stop = "restart"
    release.set()
    for control in list(manager._jobs.values()):
        control.thread.join(5)
    saved = json.loads((tmp_path / "regions" / "testland" / "manifest.json").read_text())
    assert saved["job"]["phase"] == "downloading"

    session2 = _Session()
    again = _manager(tmp_path, session2)
    assert _wait(again, "testland") == "ready"
    ranges = [h.get("Range") for url, h in session2.requests if url.startswith("https://extracts")]
    assert ranges == ["bytes=1000-"]


def test_pause_and_resume(tmp_path, fake_import):
    session = _Session()
    release = threading.Event()
    session.pbf_chunks = _blocking_chunks(release)
    manager = _manager(tmp_path, session)
    manager.add("testland")
    _wait(manager, "testland", states=("downloading",))
    manager.pause("testland")
    release.set()
    assert _wait(manager, "testland", states=("paused",)) == "paused"
    manager._jobs.get("testland") and manager._jobs["testland"].thread.join(5)
    session.pbf_chunks = None
    manager.resume("testland")
    assert _wait(manager, "testland") == "ready"


def test_regions_api(client):
    response = client.get("/regions")
    assert response.status_code == 200
    assert response.json()["first_run"] is True
    assert client.post("/regions/add", json={}).status_code == 422
    assert client.post("/regions/remove", json={"id": "nowhere"}).status_code == 409
    assert client.post("/regions/explode", json={"id": "x"}).status_code == 404
    margin = client.post("/regions/margin", json={"margin_bytes": 5 * 10**9})
    assert margin.json()["disk"]["margin"] == 5 * 10**9
    assert client.get("/regions/coverage").json() == {"type": "FeatureCollection", "features": []}


def test_place_search_ranks_exact_names_then_kind_then_distance(tmp_path, fake_import):
    manager = _manager(tmp_path)
    manager.add("testland")
    _wait(manager, "testland")
    names = [r["name"] for r in manager.search_places("bell", near=(10.0, 45.0))]
    # Places first (city, then peak), then other names nearest first.
    assert names[:2] == ["Città Bella", "Monte Bello"]
    assert set(names[2:]) == {"Via Bella", "Lago Bello"}
    [exact] = manager.search_places("via bella")[:1]
    assert exact["name"] == "Via Bella" and exact["region"] == "testland"
    assert exact["lon"] == pytest.approx(10.005) and exact["lat"] == pytest.approx(45.0)
    assert manager.search_places("nowhere") == []
