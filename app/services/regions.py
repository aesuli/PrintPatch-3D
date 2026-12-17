"""Regions: the Geofabrik extracts and DEM tiles kept on this computer.

A region is a Geofabrik extract (OSM, imported into an ``OSMStore``) plus the
1° DEM tiles its polygon touches. Tiles are shared between regions: removing
one deletes only the tiles no other region needs.

Each region has ``<regions_dir>/<dir>/manifest.json`` with what is installed
and the job in progress, if any. Jobs run in a thread per region: at most
``_DOWNLOADS`` download at once and one processes at a time. A restart resumes
interrupted jobs; partial downloads continue where they stopped.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

import requests

from .dem import tile_name
from .osm_store import (STORE_VERSION, ImportCancelled, OSMStore, Rule, _merge_nearby,
                        import_pbf)

logger = logging.getLogger(__name__)

TILE_BYTES = 3601 * 3601 * 2  # one 1-arc-second .hgt tile
_DOWNLOADS = 2
_TILE_WORKERS = 4
_CATALOGUE_MAX_AGE_S = 7 * 24 * 3600
_UPDATE_CHECK_EVERY_S = 12 * 3600
_SAVE_EVERY_S = 2.0
_USER_AGENT = "PrintPatch3D/0.1 (region downloader)"

# Until this computer has measured its own (stats.json): store size and
# filtered PBF size as fractions of the extract, processing speed in bytes of
# extract per second. From the Italy trial (2.26 GB extract: 67 s filter,
# 23 min import, 42 s index; 2.02 GB filtered, 4.7 GB store).
_DEFAULT_STATS = {
    "download_bps": None,
    "process_bps": 1.6e6,
    "store_ratio": 2.1,
    "filtered_ratio": 0.9,
    "step_share": {"filter": 0.05, "import": 0.92, "index": 0.03},
}

ACTIVE_PHASES = ("queued", "downloading", "waiting", "processing")


class RegionError(Exception):
    """A request the region manager refuses; the message is for the user."""


class _Stop(Exception):
    def __init__(self, reason: str):
        self.reason = reason  # "cancel", "pause" or "restart"


def region_dir_name(region_id: str) -> str:
    return region_id.replace("/", "--")


def tiles_for_geometry(geometry: Any) -> list[str]:
    """Names of the 1° tiles the polygon touches."""
    from shapely.geometry import box

    west, south, east, north = geometry.bounds
    names = []
    for lat in range(math.floor(south), math.ceil(north)):
        for lon in range(math.floor(west), math.ceil(east)):
            if geometry.intersects(box(lon, lat, lon + 1, lat + 1)):
                names.append(tile_name(lat, lon))
    return names


def _iso_date(header: str | None) -> str | None:
    if not header:
        return None
    try:
        return parsedate_to_datetime(header).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _dir_bytes(path: Path) -> int:
    total = 0
    if path.is_dir():
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return total


@dataclass
class CatalogueEntry:
    id: str
    name: str
    parent: str | None
    pbf: str
    geometry: Any  # shapely


class Catalogue:
    """Geofabrik's ``index-v1.json``, cached in the regions folder."""

    def __init__(self, folder: Path, url: str, session: requests.Session):
        self.path = folder / "catalogue.json"
        self.heads_path = folder / "catalogue-heads.json"
        self.url = url
        self.session = session
        self._entries: dict[str, CatalogueEntry] | None = None
        self._heads: dict[str, dict] = _read_json(self.heads_path, {})
        self._lock = threading.Lock()
        self.measured_bps: float | None = None

    def fetched_at(self) -> float | None:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return None

    def entries(self, refresh: bool = False) -> dict[str, CatalogueEntry]:
        with self._lock:
            age = time.time() - (self.fetched_at() or 0)
            if refresh or not self.path.exists() or age > _CATALOGUE_MAX_AGE_S:
                try:
                    start = time.monotonic()
                    resp = self.session.get(self.url, timeout=60)
                    resp.raise_for_status()
                    elapsed = max(1e-3, time.monotonic() - start)
                    self.measured_bps = len(resp.content) / elapsed
                    data = resp.json()
                    _write_json(self.path, data)
                    self._entries = None
                except Exception as exc:
                    if not self.path.exists():
                        raise RegionError(f"Cannot download the Geofabrik catalogue: {exc}") from exc
                    logger.warning("catalogue refresh failed, using the cached one: %s", exc)
            if self._entries is None:
                self._entries = self._parse(_read_json(self.path, {"features": []}))
            return self._entries

    @staticmethod
    def _parse(data: dict) -> dict[str, CatalogueEntry]:
        from shapely.geometry import shape

        out = {}
        for feature in data.get("features", []):
            props = feature.get("properties", {})
            urls = props.get("urls", {})
            if not props.get("id") or not urls.get("pbf") or not feature.get("geometry"):
                continue
            try:
                geometry = shape(feature["geometry"])
            except Exception:
                continue
            out[props["id"]] = CatalogueEntry(props["id"], props.get("name", props["id"]),
                                              props.get("parent"), urls["pbf"], geometry)
        return out

    def get(self, region_id: str) -> CatalogueEntry:
        entry = self.entries().get(region_id)
        if entry is None:
            raise RegionError(f"Unknown region {region_id!r}")
        return entry

    def ancestors(self, region_id: str) -> list[str]:
        out, entries = [], self.entries()
        parent = entries[region_id].parent if region_id in entries else None
        while parent and parent in entries and parent not in out:
            out.append(parent)
            parent = entries[parent].parent
        return out

    def head(self, region_id: str, max_age_s: float = 6 * 3600) -> dict:
        """Size and date of the extract on Geofabrik (cached)."""
        cached = self._heads.get(region_id)
        if cached and time.time() - cached.get("checked", 0) < max_age_s:
            return cached
        entry = self.get(region_id)
        try:
            resp = self.session.head(entry.pbf, timeout=20, allow_redirects=True)
            resp.raise_for_status()
            info = {"bytes": int(resp.headers.get("Content-Length") or 0) or None,
                    "date": _iso_date(resp.headers.get("Last-Modified")),
                    "checked": time.time()}
        except Exception as exc:
            logger.warning("HEAD %s failed: %s", entry.pbf, exc)
            return cached or {"bytes": None, "date": None, "checked": 0}
        with self._lock:
            self._heads[region_id] = info
            _write_json(self.heads_path, self._heads)
        return info


class _Job:
    """Control of one running job thread."""

    def __init__(self):
        self.stop: str | None = None  # "cancel" | "pause" | "restart"
        self.thread: threading.Thread | None = None

    def check(self) -> None:
        if self.stop:
            raise _Stop(self.stop)

    def acquire(self, slot: Any) -> None:
        """Wait for a semaphore or lock, still answering pause and cancel."""
        while not slot.acquire(timeout=0.5):
            self.check()


class RegionManager:
    def __init__(self, regions_dir: Path, tiles_dir: Path, *, catalogue_url: str,
                 tile_url: str, rules: dict[str, list[Rule]],
                 cache_dirs: dict[str, Path] | None = None,
                 default_margin_bytes: int = 10 * 10**9,
                 start_jobs: bool = True,
                 session: requests.Session | None = None,
                 on_change: Callable[[], None] | None = None):
        self.dir = regions_dir
        self.tiles_dir = tiles_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tiles_dir.mkdir(parents=True, exist_ok=True)
        self.tile_url = tile_url
        self.rules = rules
        self.cache_dirs = cache_dirs or {}
        self.on_change = on_change
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = _USER_AGENT
        self.catalogue = Catalogue(self.dir, catalogue_url, self.session)
        self.settings_path = self.dir / "settings.json"
        self.stats_path = self.dir / "stats.json"
        self.default_margin_bytes = default_margin_bytes
        self._lock = threading.RLock()
        self._downloads = threading.Semaphore(_DOWNLOADS)
        self._processing = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._stores: dict[str, OSMStore] = {}
        self._saved_at: dict[str, float] = {}
        self._update_check_at = 0.0
        self.regions: dict[str, dict] = {}
        for path in sorted(self.dir.glob("*/manifest.json")):
            manifest = _read_json(path, None)
            if manifest and manifest.get("id"):
                self.regions[manifest["id"]] = manifest
        if start_jobs:
            for region_id, manifest in self.regions.items():
                job = manifest.get("job")
                if job and job.get("phase") in ACTIVE_PHASES:
                    job["phase"] = "queued"
                    self._start(region_id)

    # ── paths and persistence ───────────────────────────────────────
    def region_path(self, region_id: str) -> Path:
        return self.dir / region_dir_name(region_id)

    def _save(self, region_id: str, force: bool = True) -> None:
        now = time.monotonic()
        if not force and now - self._saved_at.get(region_id, 0) < _SAVE_EVERY_S:
            return
        self._saved_at[region_id] = now
        manifest = self.regions.get(region_id)
        if manifest is not None:
            _write_json(self.region_path(region_id) / "manifest.json", manifest)
        if force and self.on_change:
            self.on_change()

    def stats(self) -> dict:
        return {**_DEFAULT_STATS, **_read_json(self.stats_path, {})}

    def _record_stats(self, **values: float) -> None:
        stats = _read_json(self.stats_path, {})
        for key, value in values.items():
            old = stats.get(key)
            # A running mean that follows the latest runs.
            stats[key] = value if old is None else 0.5 * old + 0.5 * value
        _write_json(self.stats_path, stats)

    def margin_bytes(self) -> int:
        return int(_read_json(self.settings_path, {}).get(
            "margin_bytes", self.default_margin_bytes))

    def set_margin_bytes(self, value: int) -> None:
        if value < 0:
            raise RegionError("The safety margin cannot be negative")
        _write_json(self.settings_path, {**_read_json(self.settings_path, {}),
                                         "margin_bytes": int(value)})

    def download_bps(self) -> float | None:
        return self.stats().get("download_bps") or self.catalogue.measured_bps

    # ── stores, for OSM queries ─────────────────────────────────────
    def stores_for(self, bbox: tuple[float, float, float, float]) -> list[tuple[str, OSMStore]]:
        """Stores of ready regions whose polygon meets the box."""
        from shapely.geometry import box

        patch = box(*bbox)
        out = []
        with self._lock:
            for region_id, manifest in sorted(self.regions.items()):
                if not self._usable(manifest):
                    continue
                if not self._polygon(region_id).intersects(patch):
                    continue
                store = self._stores.get(region_id)
                if store is None:
                    store = OSMStore(self.region_path(region_id) / "osm.sqlite")
                    self._stores[region_id] = store
                out.append((region_id, store))
        return out

    def search_places(self, text: str, near: tuple[float, float] | None = None,
                      limit: int = 12) -> list[dict]:
        """Named places in every ready region, best first: names that equal
        the text, then those that start with it, then the rest; within each,
        towns before streets, then nearest to ``near`` (lon, lat)."""
        import math
        import unicodedata

        def fold(value: str) -> str:
            plain = unicodedata.normalize("NFKD", value.casefold())
            return "".join(c for c in plain if not unicodedata.combining(c)).strip()

        wanted = fold(text)
        with self._lock:
            ready = [rid for rid, m in sorted(self.regions.items()) if self._usable(m)]
        found: list[dict] = []
        for region_id in ready:
            with self._lock:
                store = self._stores.get(region_id)
                if store is None:
                    store = OSMStore(self.region_path(region_id) / "osm.sqlite")
                    self._stores[region_id] = store
            found.extend({**item, "region": region_id} for item in store.search(text))
        results = []
        # Overlapping regions hold the same objects.
        for item in _merge_nearby(found):
            west, south, east, north = item["bbox"]
            lon, lat = (west + east) / 2, (south + north) / 2
            names = [fold(item["name"])] + ([fold(item["name_en"])] if item["name_en"] else [])
            match = 0 if wanted in names else 1 if any(n.startswith(wanted) for n in names) else 2
            distance = 0.0
            if near is not None:
                dx = (lon - near[0]) * math.cos(math.radians(lat))
                distance = math.hypot(dx, lat - near[1])
            results.append({**item, "lon": lon, "lat": lat,
                            "_order": (match, item["rank"], distance)})
        best = sorted(results, key=lambda item: item["_order"])[:limit]
        for item in best:
            del item["_order"]
        return best

    def coverage_of(self, bbox: tuple[float, float, float, float]) -> float:
        """Fraction of the box inside regions with OSM ready."""
        from shapely.geometry import box
        from shapely.ops import unary_union

        patch = box(*bbox)
        with self._lock:
            polygons = [self._polygon(rid) for rid, m in self.regions.items() if self._usable(m)]
        if not polygons or patch.area == 0:
            return 0.0
        return float(unary_union(polygons).intersection(patch).area / patch.area)

    def fingerprint(self) -> str:
        """Changes whenever the OSM data on this computer changes."""
        with self._lock:
            return ";".join(f"{rid}@{m['installed']['installed_at']}"
                            for rid, m in sorted(self.regions.items())
                            if self._usable(m))

    @staticmethod
    def _usable(manifest: dict) -> bool:
        installed = manifest.get("installed")
        return bool(installed) and installed.get("store_version") == STORE_VERSION

    def _polygon(self, region_id: str):
        from shapely.geometry import shape

        cache = getattr(self, "_polygons", None)
        if cache is None:
            cache = self._polygons = {}
        if region_id not in cache:
            cache[region_id] = shape(self.regions[region_id]["geometry"])
        return cache[region_id]

    # ── requests ────────────────────────────────────────────────────
    def conflict(self, region_id: str) -> str | None:
        """Why the region cannot be added, or None."""
        if region_id in self.regions:
            return "Already in your regions"
        for ancestor in self.catalogue.ancestors(region_id):
            if ancestor in self.regions:
                return f"Inside {self.regions[ancestor]['name']}, which you already have"
        for other in self.regions:
            if region_id in self.catalogue.ancestors(other):
                return f"Contains {self.regions[other]['name']}: remove it first"
        return None

    def add(self, region_id: str) -> dict:
        from shapely.geometry import mapping

        entry = self.catalogue.get(region_id)
        with self._lock:
            reason = self.conflict(region_id)
            if reason:
                raise RegionError(reason)
            estimate = self.estimate(region_id)
            if not estimate["fits"]:
                raise RegionError(estimate["fit_message"])
            path = [self.catalogue.entries()[a].name for a in reversed(self.catalogue.ancestors(region_id))]
            manifest = {
                "id": region_id,
                "name": entry.name,
                "path": path,
                "pbf_url": entry.pbf,
                "geometry": mapping(entry.geometry.simplify(0.01)),
                "bbox": list(entry.geometry.bounds),
                "tiles": tiles_for_geometry(entry.geometry),
                "added_at": _now(),
                "installed": None,
                "latest_date": estimate["osm_date"],
                "latest_checked": time.time(),
                "job": self._new_job("install", estimate),
            }
            self.regions[region_id] = manifest
            self.region_path(region_id).mkdir(parents=True, exist_ok=True)
            self._save(region_id)
            self._start(region_id)
            return manifest

    def _new_job(self, kind: str, estimate: dict | None = None) -> dict:
        return {"kind": kind, "phase": "queued", "queued_at": time.time(),
                "osm": {"done": 0, "total": (estimate or {}).get("osm_bytes"), "bps": None},
                "dem": {"done": 0, "total": 0, "existing": 0},
                "step": None, "step_started": None, "error": None,
                "downloaded_tiles": []}

    def update(self, region_id: str) -> None:
        with self._lock:
            manifest = self._get(region_id)
            if manifest.get("job"):
                raise RegionError("This region already has a job")
            if not manifest.get("installed"):
                raise RegionError("This region is not installed yet")
            head = self.catalogue.head(region_id, max_age_s=0)
            manifest["job"] = self._new_job("update", {"osm_bytes": head.get("bytes")})
            self._save(region_id)
            self._start(region_id)

    def pause(self, region_id: str) -> None:
        with self._lock:
            job = self._get(region_id).get("job")
            if not job or job["phase"] not in ("queued", "downloading"):
                raise RegionError("Only a download can be paused")
            control = self._jobs.get(region_id)
            if control:
                control.stop = "pause"
            job["phase"] = "paused"
            self._save(region_id)

    def resume(self, region_id: str) -> None:
        with self._lock:
            job = self._get(region_id).get("job")
            if not job or job["phase"] not in ("paused", "failed"):
                raise RegionError("Nothing to resume")
            control = self._jobs.get(region_id)
            if control and control.thread and control.thread.is_alive():
                raise RegionError("The job is still stopping; try again in a moment")
            job.update(phase="queued", error=None, queued_at=time.time())
            self._save(region_id)
            self._start(region_id)

    retry = resume

    def cancel(self, region_id: str) -> None:
        """Stop the job and drop its partial files; an install leaves no trace."""
        with self._lock:
            manifest = self._get(region_id)
            if not manifest.get("job"):
                raise RegionError("No job to cancel")
            control = self._jobs.get(region_id)
            if control and control.thread and control.thread.is_alive():
                control.stop = "cancel"
                return
            self._finish_cancel(region_id)

    def _finish_cancel(self, region_id: str) -> None:
        manifest = self.regions[region_id]
        job = manifest.get("job") or {}
        shutil.rmtree(self.region_path(region_id) / "work", ignore_errors=True)
        (self.region_path(region_id) / "osm.sqlite.part").unlink(missing_ok=True)
        if manifest.get("installed"):
            manifest["job"] = None
            self._save(region_id)
            return
        needed = self._tiles_needed(exclude=region_id)
        for name in job.get("downloaded_tiles", []):
            if name not in needed:
                self._delete_tile(name)
        self._forget(region_id)

    def remove(self, region_id: str) -> dict:
        with self._lock:
            manifest = self._get(region_id)
            if manifest.get("job") and manifest["job"]["phase"] in ACTIVE_PHASES:
                raise RegionError("Cancel the job first")
            freed = self.frees_bytes(region_id)
            needed = self._tiles_needed(exclude=region_id)
            for name in manifest.get("tiles", []):
                if name not in needed:
                    self._delete_tile(name)
            self._forget(region_id)
            return {"freed_bytes": freed}

    def _forget(self, region_id: str) -> None:
        store = self._stores.pop(region_id, None)
        if store is not None:
            store.close()
        getattr(self, "_polygons", {}).pop(region_id, None)
        self.regions.pop(region_id, None)
        shutil.rmtree(self.region_path(region_id), ignore_errors=True)
        if self.on_change:
            self.on_change()

    def _get(self, region_id: str) -> dict:
        manifest = self.regions.get(region_id)
        if manifest is None:
            raise RegionError(f"{region_id!r} is not one of your regions")
        return manifest

    # ── tiles ───────────────────────────────────────────────────────
    def _tiles_needed(self, exclude: str | None = None) -> set[str]:
        return {name for rid, m in self.regions.items() if rid != exclude
                for name in m.get("tiles", [])}

    def _tile_on_disk(self, name: str) -> bool:
        return ((self.tiles_dir / f"{name}.hgt").exists()
                or (self.tiles_dir / f"{name}.none").exists())

    def _delete_tile(self, name: str) -> None:
        from .dem import forget_tiles

        for suffix in (".hgt", ".none", ".hgt.part"):
            (self.tiles_dir / f"{name}{suffix}").unlink(missing_ok=True)
        forget_tiles()

    def unused_tiles(self) -> list[Path]:
        needed = self._tiles_needed()
        return [p for p in sorted(self.tiles_dir.glob("*.hgt")) if p.stem not in needed]

    def delete_unused_tiles(self) -> dict:
        with self._lock:
            files = self.unused_tiles()
            freed = sum(p.stat().st_size for p in files)
            for path in files:
                self._delete_tile(path.stem)
            return {"freed_bytes": freed, "tiles": len(files)}

    # ── jobs ────────────────────────────────────────────────────────
    def _start(self, region_id: str) -> None:
        control = _Job()
        self._jobs[region_id] = control
        control.thread = threading.Thread(target=self._run, args=(region_id, control),
                                          name=f"region-{region_id}", daemon=True)
        control.thread.start()

    def _set(self, region_id: str, force: bool = True, **fields: Any) -> None:
        with self._lock:
            job = self.regions[region_id]["job"]
            job.update(fields)
            self._save(region_id, force=force)

    def _run(self, region_id: str, control: _Job) -> None:
        work = self.region_path(region_id) / "work"
        try:
            control.acquire(self._downloads)
            try:
                control.check()
                self._set(region_id, phase="downloading")
                pbf = self._download_all(region_id, control, work)
            finally:
                self._downloads.release()
            self._set(region_id, phase="waiting")
            control.acquire(self._processing)
            try:
                control.check()
                self._set(region_id, phase="processing")
                self._process(region_id, control, pbf, work)
            finally:
                self._processing.release()
        except _Stop as stop:
            with self._lock:
                if stop.reason == "restart":
                    pass  # the manifest keeps the phase: the next start resumes
                elif stop.reason == "pause":
                    self._set(region_id, phase="paused")
                else:
                    self._finish_cancel(region_id)
        except Exception as exc:  # reported to the user, partial files kept
            logger.exception("region %s failed", region_id)
            with self._lock:
                job = self.regions.get(region_id, {}).get("job")
                if job is not None:
                    failed_in = "processing" if job["phase"] in ("waiting", "processing") else "download"
                    self._set(region_id, phase="failed",
                              error={"in": failed_in, "message": str(exc)[:300],
                                     "at": _now()})
        finally:
            with self._lock:
                if self._jobs.get(region_id) is control:
                    self._jobs.pop(region_id, None)

    def _download_all(self, region_id: str, control: _Job, work: Path) -> Path:
        manifest = self.regions[region_id]
        work.mkdir(parents=True, exist_ok=True)
        errors: list[BaseException] = []

        def tiles() -> None:
            try:
                self._download_tiles(region_id, control)
            except BaseException as exc:  # noqa: BLE001 — re-raised below
                errors.append(exc)

        thread = threading.Thread(target=tiles, daemon=True)
        thread.start()
        try:
            pbf = self._download_pbf(region_id, control, manifest["pbf_url"], work)
        finally:
            thread.join()
        if errors:
            raise errors[0]
        return pbf

    def _download_pbf(self, region_id: str, control: _Job, url: str, work: Path) -> Path:
        done_path = work / "extract.osm.pbf"
        if done_path.exists():
            size = done_path.stat().st_size
            self._set(region_id, osm={"done": size, "total": size, "bps": None})
            return done_path
        part = work / "extract.osm.pbf.part"
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with self.session.get(url, headers=headers, stream=True, timeout=60) as resp:
            if resp.status_code == 416:  # already complete
                offset, resp_ok = part.stat().st_size, True
            else:
                resp.raise_for_status()
                resp_ok = False
            if not resp_ok:
                if offset and resp.status_code != 206:
                    offset = 0  # the server ignored the range: start over
                total = offset + int(resp.headers.get("Content-Length") or 0) or None
                date = _iso_date(resp.headers.get("Last-Modified"))
                with self._lock:
                    self.regions[region_id]["job"]["osm_date"] = date
                done, window_start, window_bytes, bps = offset, time.monotonic(), 0, None
                started, started_bytes = time.monotonic(), offset
                with part.open("ab" if offset else "wb") as out:
                    for chunk in resp.iter_content(1 << 20):
                        control.check()
                        out.write(chunk)
                        done += len(chunk)
                        window_bytes += len(chunk)
                        elapsed = time.monotonic() - window_start
                        if elapsed >= 1.0:
                            bps = window_bytes / elapsed
                            window_start, window_bytes = time.monotonic(), 0
                            self._set(region_id, force=False,
                                      osm={"done": done, "total": total, "bps": bps})
                spent = time.monotonic() - started
                if spent > 5 and done - started_bytes > 0:
                    self._record_stats(download_bps=(done - started_bytes) / spent)
        part.replace(done_path)
        size = done_path.stat().st_size
        self._set(region_id, osm={"done": size, "total": size, "bps": None})
        return done_path

    def _download_tiles(self, region_id: str, control: _Job) -> None:
        names = list(self.regions[region_id]["tiles"])
        missing = [n for n in names if not self._tile_on_disk(n)]
        lock = threading.Lock()
        state = {"done": len(names) - len(missing), "total": len(names),
                 "existing": len(names) - len(missing)}
        self._set(region_id, dem=dict(state))

        def fetch(name: str) -> None:
            control.check()
            self._download_tile(name, control)
            with lock:
                state["done"] += 1
                with self._lock:
                    job = self.regions[region_id]["job"]
                    job["downloaded_tiles"].append(name)
                    job["dem"] = dict(state)
                self._save(region_id, force=False)

        with ThreadPoolExecutor(_TILE_WORKERS) as pool:
            for future in [pool.submit(fetch, n) for n in missing]:
                future.result()
        self._set(region_id, dem=dict(state))

    def _download_tile(self, name: str, control: _Job) -> None:
        url = self.tile_url.format(lat=name[:3], name=name)
        target = self.tiles_dir / f"{name}.hgt"
        part = self.tiles_dir / f"{name}.hgt.part"
        with self.session.get(url, stream=True, timeout=120) as resp:
            if resp.status_code in (403, 404):
                # The source has no tile here (open sea): reads as 0 m.
                (self.tiles_dir / f"{name}.none").touch()
                return
            resp.raise_for_status()
            resp.raw.decode_content = False
            try:
                with gzip.GzipFile(fileobj=resp.raw) as source, part.open("wb") as out:
                    while chunk := source.read(1 << 20):
                        control.check()
                        out.write(chunk)
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)

    def _process(self, region_id: str, control: _Job, pbf: Path, work: Path) -> None:
        folder = self.region_path(region_id)
        new_store = folder / "osm.new.sqlite"
        started = time.monotonic()

        def on_step(step: str) -> None:
            self._set(region_id, step=step, step_started=time.time())

        def cancelled() -> bool:
            return control.stop == "cancel"

        try:
            stats = import_pbf(pbf, new_store, self.rules, work, on_step=on_step,
                               cancelled=cancelled)
        except ImportCancelled:
            raise _Stop("cancel")
        spent = time.monotonic() - started
        pbf_bytes = pbf.stat().st_size
        store_bytes = new_store.stat().st_size
        self._record_stats(process_bps=pbf_bytes / max(spent, 1e-3),
                           store_ratio=store_bytes / max(pbf_bytes, 1))
        logger.info("region %s processed in %.0f s: %s", region_id, spent, stats)
        with self._lock:
            manifest = self.regions[region_id]
            old = self._stores.pop(region_id, None)
            if old is not None:
                old.close()
            new_store.replace(folder / "osm.sqlite")
            job = manifest["job"]
            manifest["installed"] = {
                "osm_date": job.get("osm_date"),
                "store_version": STORE_VERSION,
                "installed_at": _now(),
            }
            if job.get("osm_date"):
                manifest["latest_date"] = max(job["osm_date"], manifest.get("latest_date") or "")
            manifest["job"] = None
            self._save(region_id)
        shutil.rmtree(work, ignore_errors=True)

    def shutdown(self) -> None:
        """Stop the job threads, keeping their state for the next start."""
        with self._lock:
            controls = list(self._jobs.values())
        for control in controls:
            control.stop = control.stop or "restart"
        for control in controls:
            if control.thread:
                control.thread.join(timeout=5)

    # ── updates ─────────────────────────────────────────────────────
    def check_updates(self, force: bool = False) -> None:
        """Ask Geofabrik for the date of each installed extract, in the
        background, at most every 12 hours."""
        if not force and time.time() - self._update_check_at < _UPDATE_CHECK_EVERY_S:
            return
        self._update_check_at = time.time()

        def run() -> None:
            for region_id in list(self.regions):
                head = self.catalogue.head(region_id, max_age_s=0)
                with self._lock:
                    manifest = self.regions.get(region_id)
                    if manifest is not None and head.get("date"):
                        manifest["latest_date"] = head["date"]
                        manifest["latest_checked"] = time.time()
                        self._save(region_id, force=False)

        threading.Thread(target=run, daemon=True, name="region-updates").start()

    # ── estimates and disk ──────────────────────────────────────────
    def estimate(self, region_id: str) -> dict:
        """Size, time and disk check of adding a region from the catalogue."""
        entry = self.catalogue.get(region_id)
        head = self.catalogue.head(region_id)
        stats = self.stats()
        names = tiles_for_geometry(entry.geometry)
        new_tiles = [n for n in names if not self._tile_on_disk(n)
                     and n not in self._tiles_needed()]
        shared = len(names) - len(new_tiles)
        osm_bytes = head.get("bytes")
        dem_bytes = len(new_tiles) * TILE_BYTES
        store_bytes = int((osm_bytes or 0) * stats["store_ratio"])
        temp_bytes = int((osm_bytes or 0) * (1 + stats["filtered_ratio"]))
        bps = self.download_bps()
        download_s = ((osm_bytes or 0) + dem_bytes) / bps if bps else None
        process_s = (osm_bytes or 0) / stats["process_bps"] if osm_bytes else None
        disk = self.disk()
        free_after = disk["free_after_jobs"] - store_bytes - dem_bytes
        free_at_peak = free_after - temp_bytes
        fits = osm_bytes is not None and free_at_peak >= disk["margin"]
        if osm_bytes is None:
            message = "The size of this extract is unknown (Geofabrik did not answer)"
        elif fits:
            message = None
        else:
            message = (f"Needs about {_gb(store_bytes + dem_bytes + temp_bytes)} while "
                       f"processing; {_gb(disk['free_after_jobs'])} will be free and "
                       f"{_gb(disk['margin'])} must stay free")
        return {
            "id": region_id, "name": entry.name,
            "path": [self.catalogue.entries()[a].name
                     for a in reversed(self.catalogue.ancestors(region_id))],
            "osm_bytes": osm_bytes, "osm_date": head.get("date"),
            "tiles": len(names), "tiles_new": len(new_tiles), "tiles_shared": shared,
            "dem_bytes": dem_bytes, "store_bytes": store_bytes,
            "done_bytes": store_bytes + dem_bytes, "temp_bytes": temp_bytes,
            "download_s": download_s, "process_s": process_s,
            "free_after_bytes": free_after, "fits": fits, "fit_message": message,
            "conflict": self.conflict(region_id),
        }

    def frees_bytes(self, region_id: str) -> int:
        manifest = self.regions[region_id]
        needed = self._tiles_needed(exclude=region_id)
        tiles = sum((self.tiles_dir / f"{n}.hgt").stat().st_size
                    for n in manifest.get("tiles", [])
                    if n not in needed and (self.tiles_dir / f"{n}.hgt").exists())
        return _dir_bytes(self.region_path(region_id)) + tiles

    def _job_needs(self, manifest: dict) -> int:
        """Bytes a job will still write before it ends (at its peak)."""
        job = manifest.get("job")
        if not job or job["phase"] not in ACTIVE_PHASES + ("paused",):
            return 0
        stats = self.stats()
        osm_total = job["osm"].get("total") or 0
        remaining = max(0, osm_total - (job["osm"].get("done") or 0))
        dem = job["dem"]
        remaining += max(0, (dem.get("total") or len(manifest.get("tiles", [])))
                         - (dem.get("done") or 0)) * TILE_BYTES
        if job["phase"] != "processing":
            remaining += int(osm_total * (stats["filtered_ratio"] + stats["store_ratio"]))
        else:
            remaining += int(osm_total * stats["store_ratio"]) - _dir_bytes(
                self.region_path(manifest["id"]) / "work") // 2
        return max(0, remaining)

    def disk(self) -> dict:
        usage = shutil.disk_usage(self.dir)
        with self._lock:
            manifests = list(self.regions.values())
            osm = sum(_file_bytes(self.region_path(m["id"]) / "osm.sqlite") for m in manifests)
            temporary = sum(_dir_bytes(self.region_path(m["id"]) / "work")
                            + _file_bytes(self.region_path(m["id"]) / "osm.new.sqlite")
                            for m in manifests)
            needed = self._tiles_needed()
            reserved = sum(self._job_needs(m) for m in manifests)
        dem = unused = unused_count = 0
        for path in self.tiles_dir.glob("*.hgt"):
            size = _file_bytes(path)
            dem += size
            if path.stem not in needed:
                unused += size
                unused_count += 1
        others = {name: _dir_bytes(path) for name, path in self.cache_dirs.items()}
        margin = self.margin_bytes()
        return {
            "total": usage.total, "free": usage.free,
            "osm": osm, "dem": dem, "dem_unused": unused, "dem_unused_tiles": unused_count,
            "temporary": temporary, **others,
            "used": osm + dem + temporary + sum(others.values()),
            "reserved": reserved,
            "free_after_jobs": usage.free - reserved,
            "margin": margin,
            "low": usage.free - reserved < margin,
        }

    # ── views ───────────────────────────────────────────────────────
    def view(self) -> dict:
        self.check_updates()
        stats = self.stats()
        with self._lock:
            queue = sorted((m["job"]["queued_at"], rid) for rid, m in self.regions.items()
                           if m.get("job") and m["job"]["phase"] in ("queued", "waiting"))
            positions = {rid: i + 1 for i, (_t, rid) in enumerate(queue)}
            regions = [self._region_view(m, stats, positions.get(rid))
                       for rid, m in sorted(self.regions.items(),
                                            key=lambda kv: kv[1]["added_at"])]
        return {
            "first_run": not regions,
            "regions": regions,
            "disk": self.disk(),
            "download_bps": self.download_bps(),
            "catalogue_fetched_at": self.catalogue.fetched_at(),
        }

    def _region_view(self, manifest: dict, stats: dict, position: int | None) -> dict:
        job = manifest.get("job")
        installed = manifest.get("installed")
        needed_elsewhere = self._tiles_needed(exclude=manifest["id"])
        tiles = manifest.get("tiles", [])
        on_disk = sum(1 for n in tiles if self._tile_on_disk(n))
        shared_with: dict[str, int] = {}
        for rid, other in self.regions.items():
            if rid != manifest["id"]:
                common = len(set(tiles) & set(other.get("tiles", [])))
                if common:
                    shared_with[other["name"]] = common
        if job:
            state = job["phase"]
        elif installed and installed.get("store_version") != STORE_VERSION:
            state = "rebuild"
        else:
            state = "ready"
        latest = manifest.get("latest_date")
        update_available = bool(installed and latest and installed.get("osm_date")
                                and latest > installed["osm_date"])
        view = {
            "id": manifest["id"], "name": manifest["name"], "path": manifest.get("path", []),
            "state": state,
            "installed": installed,
            "osm_bytes": _file_bytes(self.region_path(manifest["id"]) / "osm.sqlite"),
            "tiles": len(tiles), "tiles_on_disk": on_disk,
            "dem_bytes": sum(_file_bytes(self.tiles_dir / f"{n}.hgt") for n in tiles),
            "tiles_shared_with": shared_with,
            "tiles_kept_on_remove": len(set(tiles) & needed_elsewhere),
            "frees_bytes": self.frees_bytes(manifest["id"]),
            "latest_date": latest,
            "update_available": update_available,
            "update_bytes": (self.catalogue._heads.get(manifest["id"]) or {}).get("bytes"),
            "queue_position": position,
            "job": None,
        }
        if job:
            osm_total = job["osm"].get("total")
            step = job.get("step")
            step_elapsed = time.time() - job["step_started"] if job.get("step_started") else None
            step_estimate = None
            if step and osm_total:
                step_estimate = osm_total / stats["process_bps"] * stats["step_share"].get(step, 0.3)
            bps = self.download_bps()
            view["job"] = {
                **{k: job.get(k) for k in ("kind", "phase", "osm", "dem", "step", "error")},
                "osm_left_s": ((osm_total - job["osm"]["done"]) / job["osm"]["bps"]
                               if osm_total and job["osm"].get("bps") else None),
                "dem_left_s": ((job["dem"]["total"] - job["dem"]["done"]) * TILE_BYTES / bps
                               if bps and job["dem"].get("total") else None),
                "step_elapsed_s": step_elapsed,
                "step_estimate_s": step_estimate,
                "process_s": osm_total / stats["process_bps"] if osm_total else None,
                "temp_bytes": int((osm_total or 0) * (1 + stats["filtered_ratio"])),
            }
        return view

    def catalogue_view(self) -> dict:
        entries = self.catalogue.entries()
        return {
            "fetched_at": self.catalogue.fetched_at(),
            "regions": [
                {"id": e.id, "name": e.name, "parent": e.parent,
                 "mine": e.id in self.regions,
                 "bytes": (self.catalogue._heads.get(e.id) or {}).get("bytes")}
                for e in sorted(entries.values(), key=lambda e: e.name.casefold())
            ],
        }

    def catalogue_geometry(self, region_id: str) -> dict:
        from shapely.geometry import mapping

        return mapping(self.catalogue.get(region_id).geometry.simplify(0.02))

    def coverage(self) -> dict:
        with self._lock:
            features = []
            for rid, manifest in self.regions.items():
                view_state = (manifest["job"]["phase"] if manifest.get("job")
                              else "ready" if self._usable(manifest) else "rebuild")
                features.append({"type": "Feature", "geometry": manifest["geometry"],
                                 "properties": {"id": rid, "name": manifest["name"],
                                                "state": view_state,
                                                "osm": self._usable(manifest)}})
        return {"type": "FeatureCollection", "features": features}


def _file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _gb(value: float) -> str:
    return f"{value / 1e9:.1f} GB"
