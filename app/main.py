"""PrintPatch 3D — FastAPI entry point.

Run with::

    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__, models
from .cache import TTLCache
from .config import settings
from .jobs import JobManager
from .library import Library, LibraryError, default_patches
from .services import progress
from .services.dem import (DEMSource, dem_grid_points, dem_grid_spacing_m, exaggerate_dem,
                           flat_grid)
from .services.estimate import built_families, estimate_cost
from .services.geo import (axis_aligned_patch_metrics, lod_for_scale, normalise_patch_data,
                           patch_metrics)
from .services.height import estimate_height, estimate_min_height
from .services.features import print_scale_decision, resolve_feature_measurements
from .services.mesh import build_full_mesh
from .services.model_files import export_to_file
from .services.parts import PART_COLORS
from .services.solids import SingleSolidError
from .services.terrain import condition_dem
from .services.buildings import pin_footprint, viewer_buildings
from .services.scene import Scene, is_building, is_building_part
from .services.landcover import (building_footprints, covered_ground,
                                 export_part_display, inset_geometries,
                                 landcover_class, patch_outline, plan_landcover,
                                 regions_geojson)
from .services.geometry_errors import empty_report, merge_reports, recording
from .services.decision_summary import (build_decision_summary, evaluate_scene,
                                        inclusion_of)
from .services.finishing import finish
from .services.osm import OSMSource, OSMSourceUnavailable
from .services.regions import RegionError, RegionManager
from .render_profiles import (PROFILE_SCHEMA_VERSION, MeshSettings, RenderProfile,
                              builtin_profile_names, list_builtin_profiles,
                              profile_schema, resolve_profile)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("printpatch")

_EXTRACT_CACHE_VERSION = "v38"


_ROAD_CATEGORY_TYPES = {
    "major": {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"},
    "local": {"residential", "unclassified", "living_street", "road"},
    "access": {"service", "track", "busway", "bus_guideway", "escape"},
    "active": {"cycleway", "path", "footway", "pedestrian", "steps"},
    "raceway": {"raceway"},
}
_CATEGORISED_ROAD_TYPES = frozenset().union(*_ROAD_CATEGORY_TYPES.values())
_AEROWAY_CATEGORY_TYPES = {
    "runway": {"runway", "airstrip"},
    "taxiway": {"taxiway"},
    "apron": {"apron"},
    "helipad": {"helipad", "heliport"},
}
_CATEGORISED_AEROWAY_TYPES = frozenset().union(*_AEROWAY_CATEGORY_TYPES.values())


def _check_patch_size(patch: models.Patch) -> None:
    longest = max(patch.width_m, patch.height_m)
    # A patch drawn at the limit comes back from the map's lon/lat a hair
    # over it.
    if longest > settings.max_patch_side_m * 1.001:
        raise HTTPException(
            413,
            f"the patch is {longest / 1000:.1f} km on its longest side; the "
            f"maximum is {settings.max_patch_side_m / 1000:.0f} km",
        )


# Waterways left out below generalisation.minor_waterways_up_to.
MINOR_WATERWAYS = ("stream", "ditch", "drain")


def minor_waterways_off(profile, mm_per_m: float) -> bool:
    return 1000.0 / mm_per_m > profile.generalisation.minor_waterways_up_to


def grid_points(profile) -> int | None:
    """The profile's terrain point budget; flat terrain keeps the default."""
    return profile.terrain.grid_points if profile.terrain.elevation_mode == "dem" else None


def with_grid_spacing(bbox, profile):
    """``bbox`` carrying the real spacing of the profile's terrain grid."""
    return replace(bbox, grid_spacing_m=dem_grid_spacing_m(bbox, grid_points(profile)))


def enabled_road_types(profile) -> frozenset[str]:
    categories = profile.transport.road_categories
    return frozenset(
        highway for category, types in _ROAD_CATEGORY_TYPES.items()
        if categories.get(category, True) for highway in types
    )


def osm_request(profile, bbox, mm_per_m: float = 1.0) -> dict:
    """The OSM families (and road types) a profile needs for a patch.

    Layers that are off are not downloaded. Building footprints (ground
    rebuild) and cliffs, walls and embankments (breaklines) also shape the
    terrain, but only by a few DEM cells: on a grid coarser than twice the
    DEM's own spacing that is lost, so they are not fetched for it alone.
    """
    layers = profile.layers
    terrain = profile.terrain
    fine = (layers.terrain and terrain.elevation_mode == "dem"
            and dem_grid_spacing_m(bbox, grid_points(profile)) <= 2 * settings.dem_native_spacing_m)
    breaklines = (terrain.breakline_cliffs or terrain.breakline_retaining_walls
                  or terrain.breakline_embankments or terrain.breakline_earthworks)
    want = []
    if layers.buildings or (fine and profile.buildings.rebuild_ground):
        want.append("buildings")
    if layers.roads:
        want.append("roads")
    if layers.water:
        rivers = "major_rivers" if minor_waterways_off(profile, mm_per_m) else "rivers"
        parts = [name for name, on in (("lakes", layers.lakes), (rivers, layers.rivers),
                                       ("coast", layers.sea)) if on]
        want.extend(["water"] if parts == ["lakes", "rivers", "coast"] else parts)
    if layers.landcover:
        want.append("landuse")
    if layers.railways:
        want.append("railways")
    if layers.walls or layers.structures or (fine and breaklines):
        want.append("structures")
    return {"want": tuple(want), "road_types": enabled_road_types(profile)}


def _scene_for_profile(scene: Scene, profile, mm_per_m: float = 1.0) -> Scene:
    """Record profile decisions at the typed rendering boundary."""
    enabled_types = enabled_road_types(profile)
    aeroway_categories = profile.transport.aeroway_categories
    enabled_aeroway_types = {
        aeroway for category, types in _AEROWAY_CATEGORY_TYPES.items()
        if aeroway_categories.get(category, True) for aeroway in types
    }
    defaults = profile.mesh_settings(mm_per_m)

    def apply(feature):
        reason = None
        if feature.rule.family == "road" and not profile.layers.roads:
            reason = "roads_disabled"
        elif feature.rule.family == "road" and (
                (
                    feature.tags.get("highway") in _CATEGORISED_ROAD_TYPES
                    and feature.tags.get("highway") not in enabled_types
                ) or (
                    feature.tags.get("aeroway") in _CATEGORISED_AEROWAY_TYPES
                    and feature.tags.get("aeroway") not in enabled_aeroway_types
                )
        ):
            reason = "transport_category_disabled"
        elif feature.rule.family == "railway" and not profile.layers.railways:
            reason = "railways_disabled"
        elif feature.rule.family == "building" and not profile.layers.buildings:
            reason = "buildings_disabled"
        elif feature.rule.family == "water" and not profile.layers.water:
            reason = "water_disabled"
        elif (feature.rule.family == "water" and feature.tags.get("waterway") in MINOR_WATERWAYS
              and minor_waterways_off(profile, mm_per_m)):
            reason = "minor_waterway_at_scale"
        elif feature.rule.scene_type == "Barrier" and not profile.layers.walls:
            reason = "walls_disabled"
        elif feature.rule.family == "landcover":
            landcover = landcover_class(feature.tags)
            if not profile.layers.landcover:
                reason = "landcover_disabled"
            elif landcover is None:
                reason = "landcover_unclassified"
            elif profile.layers.landcover and profile.landcover.classes[landcover] == "off":
                reason = "landcover_class_off"
        if reason:
            resolved = feature.with_decision("omitted", reason)
        else:
            resolved = feature.with_decision("rendered", "profile_enabled")
        if feature.rule.scene_type in {"Building", "BuildingPart"}:
            height, source = estimate_height(feature.tags, profile.mesh_settings())
            confidence = "tagged" if source in {"height", "building:height_legacy"} else "inferred"
            resolved = resolved.with_measurement(
                "height", float(height), "m", source, confidence,
            )
        for measurement in resolve_feature_measurements(feature, defaults):
            resolved = resolved.with_measurement(**measurement)
        decision = print_scale_decision(resolved, defaults)
        if decision is not None:
            resolved, status, reason = decision
            resolved = resolved.with_decision(status, reason)
        pin = pin_footprint(resolved, defaults)
        if pin is not None:
            resolved = pin.with_decision("generalised", "point_as_pin")
        return resolved

    return scene.map_features(apply)


# ── Singletons ─────────────────────────────────────────────────────────
class _MeshCache:
    """Small in-memory LRU of built meshes, keyed by every build input.

    Exporting a second format of the same model, or re-downloading it, then
    only writes the file.
    """

    def __init__(self, size: int = 3):
        self._size = size
        self._items: OrderedDict[str, tuple] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            item = self._items.get(key)
            if item is not None:
                self._items.move_to_end(key)
            return item

    def put(self, key: str, value: tuple) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class _State:
    cache: TTLCache
    regions: RegionManager
    osm: OSMSource
    dem: DEMSource
    meshes: _MeshCache
    models: _MeshCache
    jobs: JobManager
    library: Library


def _build_state() -> _State:
    state = _State()
    state.cache = TTLCache(settings.cache_dir / "api.sqlite")
    state.regions = build_region_manager()
    state.osm = OSMSource(state.cache, state.regions)
    state.dem = DEMSource()
    state.meshes = _MeshCache()
    state.models = _MeshCache(size=2)
    state.jobs = JobManager()
    state.library = Library(settings.library_dir)
    state.library.seed("patches", default_patches())
    return state


@asynccontextmanager
async def _lifespan(app: FastAPI):
    state = _build_state()
    app.state.pp = state
    prune_exports()
    logger.info("PrintPatch 3D ready on port %s (pid %d)",
                settings.port, __import__("os").getpid())
    yield
    state.jobs.shutdown()
    state.regions.shutdown()


def build_region_manager(start_jobs: bool = True) -> RegionManager:
    return RegionManager(
        settings.regions_dir, settings.dem_tiles_dir,
        catalogue_url=settings.catalogue_url, tile_url=settings.dem_tile_url,
        rules=OSMSource._query_rules(None, _ALL_FAMILIES),
        cache_dirs={"cache": settings.cache_dir, "exports": settings.downloads_dir},
        default_margin_bytes=settings.disk_margin_bytes,
        start_jobs=start_jobs,
    )


# Everything a region's store keeps: every family a profile can ask for,
# and the places the search finds.
_ALL_FAMILIES = ("buildings", "roads", "water", "landuse", "railways", "structures",
                 "places")


app = FastAPI(
    title="PrintPatch 3D",
    version=__version__,
    description="Select a map area → extract OSM + DEM → export a printable 3MF/STL/OBJ.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=models.HealthResponse)
def health() -> dict:
    return {"status": "ok", "version": __version__}


# ── Regions ──────────────────────────────────────────────────────────
def _regions() -> RegionManager:
    return app.state.pp.regions


def _region_call(fn, *args):
    try:
        return fn(*args)
    except RegionError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/regions")
def regions_view() -> dict:
    """Your regions, their jobs, and the disk."""
    return _regions().view()


@app.get("/regions/catalogue")
def regions_catalogue(refresh: bool = False) -> dict:
    """Every Geofabrik extract (no geometry)."""
    manager = _regions()
    if refresh:
        _region_call(manager.catalogue.entries, True)
    return _region_call(manager.catalogue_view)


@app.get("/regions/catalogue/info")
def regions_catalogue_info(id: str = Query(...)) -> dict:
    """Size, time and disk check of adding one extract, with its outline."""
    manager = _regions()
    info = _region_call(manager.estimate, id)
    info["geometry"] = manager.catalogue_geometry(id)
    return info


@app.get("/regions/coverage")
def regions_coverage() -> dict:
    """Outlines of your regions with their state (GeoJSON)."""
    return _regions().coverage()


@app.post("/regions/{action}")
def regions_action(action: str, body: dict = Body(...)) -> dict:
    """``add``, ``update``, ``pause``, ``resume``, ``retry``, ``cancel`` or
    ``remove`` the region ``{"id": …}``; ``margin`` sets
    ``{"margin_bytes": …}``; ``clear-cache``; ``delete-exports``;
    ``delete-unused-tiles``."""
    manager = _regions()
    if action == "margin":
        _region_call(manager.set_margin_bytes, int(body.get("margin_bytes", -1)))
        return manager.view()
    if action == "clear-cache":
        app.state.pp.cache.clear()
        app.state.pp.meshes.clear()
        app.state.pp.models.clear()
        return manager.view()
    if action == "delete-exports":
        result = prune_exports(0)
        return {**manager.view(), "result": result}
    if action == "delete-unused-tiles":
        result = manager.delete_unused_tiles()
        return {**manager.view(), "result": result}
    handlers = {"add": manager.add, "update": manager.update, "pause": manager.pause,
                "resume": manager.resume, "retry": manager.retry,
                "cancel": manager.cancel, "remove": manager.remove}
    if action not in handlers:
        raise HTTPException(404, f"Unknown action {action!r}")
    region_id = body.get("id")
    if not isinstance(region_id, str):
        raise HTTPException(422, "id is required")
    result = _region_call(handlers[action], region_id)
    view = manager.view()
    if isinstance(result, dict) and "freed_bytes" in result:
        view["result"] = result
    return view


@app.get("/profiles", response_model=models.ProfileCatalogue)
def builtin_profiles() -> dict:
    """Read-only built-in rendering profiles."""
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profiles": list_builtin_profiles(),
    }


@app.get("/profiles/schema")
def builtin_profile_schema() -> dict:
    """JSON Schema of a profile; section ``group`` is "place" or "print"."""
    return profile_schema()


@app.post("/profiles/validate", response_model=models.ValidatedProfile)
def validate_profile(document: dict = Body(...)):
    """Validate an imported profile document and return it fully resolved.

    Profiles are data-only: unknown fields and other schema versions are
    rejected.
    """
    try:
        profile = RenderProfile.model_validate(document)
    except ValidationError as exc:
        messages = [
            f"{'.'.join(str(part) for part in error['loc']) or 'profile'}: "
            f"{error['msg'].removeprefix('Value error, ')}"
            for error in exc.errors()
        ]
        raise HTTPException(422, "; ".join(messages)) from exc
    return {
        "profile": profile.model_dump(mode="json"),
        "name_is_builtin": profile.name.casefold() in builtin_profile_names(),
    }


# ── Saved profiles and patches ────────────────────────────────────────
def _library_call(fn, *args):
    try:
        return fn(*args)
    except LibraryError as exc:
        raise HTTPException(422, str(exc)) from exc


def _library_entry(kind: str, entry: Any) -> dict:
    """The entry as stored: a validated profile, or a validated patch."""
    if not isinstance(entry, dict):
        raise HTTPException(422, "entry must be an object")
    entry = {key: value for key, value in entry.items() if key != "saved_at"}
    if kind == "profiles":
        profile = validate_profile(entry)["profile"]
        if profile["name"].strip().casefold() in builtin_profile_names():
            raise HTTPException(422, "That is a built-in profile name.")
        return profile
    try:
        return models.SavedPatch.model_validate(entry).model_dump(mode="json")
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/library/{kind}")
def library_items(kind: str) -> dict:
    """Saved ``profiles`` or ``patches``, in the order first saved."""
    return {"items": _library_call(app.state.pp.library.items, kind)}


@app.post("/library/{kind}/{action}")
def library_action(kind: str, action: str, body: dict = Body(...)) -> dict:
    """``save`` ``{"entry": …}`` (by its name, in place if it exists),
    ``rename`` ``{"name": …, "to": …}``, ``delete`` ``{"name": …}``.
    Returns the list, and the index of the entry saved or renamed."""
    library: Library = app.state.pp.library
    index = None
    if action == "save":
        index = _library_call(library.save, kind, _library_entry(kind, body.get("entry")))
    elif action == "rename":
        new = str(body.get("to", ""))
        if kind == "profiles" and new.strip().casefold() in builtin_profile_names():
            raise HTTPException(422, "That is a built-in profile name.")
        index = _library_call(library.rename, kind, str(body.get("name", "")), new)
    elif action == "delete":
        _library_call(library.remove, kind, str(body.get("name", "")))
    else:
        raise HTTPException(404, f"Unknown action {action!r}")
    return {"items": library.items(kind), "index": index}


# ── Place search ─────────────────────────────────────────────────────
@app.get("/places")
def search_places(q: str, lon: float | None = None, lat: float | None = None) -> dict:
    """Named places in the downloaded regions; nearest to (lon, lat) first
    among equals."""
    text = q.strip()
    if len(text) < 2:
        return {"results": []}
    near = (lon, lat) if lon is not None and lat is not None else None
    return {"results": _regions().search_places(text, near)}


@app.post("/estimate", response_model=models.EstimateResponse)
def estimate(req: models.ExtractRequest) -> dict:
    """How long a preview and a build would take, from feature counts.

    Counting is far cheaper than downloading (seconds on 100 x 100 km), so
    the UI can warn before a patch that would take very long.
    """
    _check_patch_size(req.patch)
    profile = resolve_profile(req.profile)
    bbox = patch_metrics(req.patch, req.lod or lod_for_scale(req.mm_per_m))
    try:
        counts = app.state.pp.osm.count(bbox, **osm_request(profile, bbox, req.mm_per_m))
    except OSMSourceUnavailable as exc:
        raise HTTPException(503, f"OSM unavailable — {exc}")
    points = dem_grid_points(bbox, grid_points(profile))
    return {
        "grid_points": points,
        "grid_spacing_m": dem_grid_spacing_m(bbox, grid_points(profile)),
        "counts": counts,
        **estimate_cost(points, counts, built_families(profile.layers)),
    }


@app.post("/extract", response_model=models.ExtractResponse)
def extract(req: models.ExtractRequest):
    """Pull OSM + DEM for a bbox. This is the heavy call (~1-5s)."""
    return models.ExtractResponse(**_run_extract(req))


def _run_extract(req: models.ExtractRequest) -> dict:
    state: _State = app.state.pp

    bbox_m = patch_metrics(req.patch, req.lod or lod_for_scale(req.mm_per_m))
    west, south, east, north = bbox_m.west, bbox_m.south, bbox_m.east, bbox_m.north
    _check_patch_size(req.patch)

    # Cache key includes LOD
    effective_profile = resolve_profile(req.profile)
    bbox_m = with_grid_spacing(bbox_m, effective_profile)
    profile_key = effective_profile.model_dump_json()
    mm_per_m = req.mm_per_m
    cache_key = (
        f"extract:{_EXTRACT_CACHE_VERSION}:{state.regions.fingerprint()}:"
        f"{req.patch.model_dump_json()}:"
        f"{bbox_m.lod}:{profile_key}:{mm_per_m!r}"
    )
    cached = state.cache.get(cache_key)
    if cached:
        logger.info("/extract cache hit (%s)", cache_key)
        progress.stage("prepare", cached=True)
        return cached

    t0 = time.time()
    logger.info("/extract %s profile=%r → %s", req.patch, effective_profile.name, bbox_m.lod)

    # OSM
    progress.stage("osm")
    try:
        osm = state.osm.query(bbox_m, **osm_request(effective_profile, bbox_m, req.mm_per_m))
    except OSMSourceUnavailable as exc:
        raise HTTPException(503, f"OSM unavailable — {exc}")

    # DEM
    progress.stage("dem")
    # Flat terrain is intentionally independent of DEM coverage and service
    # availability.  It is useful for architectural/site models where relief
    # would obscure the mapped features.
    dem_points = (
        flat_grid(bbox_m)
        if effective_profile.terrain.elevation_mode == "flat"
        else state.dem.sample_grid(bbox_m, max_points=grid_points(effective_profile))
    )
    if not dem_points:
        raise HTTPException(
            503,
            "No terrain data here — add a region that covers this patch on "
            "the Regions page.",
        )
    dem_points = _exaggerated(dem_points, effective_profile)

    # Heights (attached to features so the frontend can show height tags)
    progress.stage("prepare")
    features = []
    stats_by_src: dict[str, int] = {}
    for f in osm.get("features", []):
        tags = f.get("properties", {}).get("tags", {}) or {}
        if not (is_building(tags) or is_building_part(tags)):
            features.append(f)
            continue
        h, src = estimate_height(tags, effective_profile.mesh_settings())
        min_h, min_src = estimate_min_height(
            tags, effective_profile.mesh_settings()
        )
        props = dict(f.get("properties", {}))
        props["height_estimated"] = round(h, 2)
        props["height_source"] = src
        props["min_height_estimated"] = round(min_h, 2)
        props["min_height_source"] = min_src
        stats_by_src[src] = stats_by_src.get(src, 0) + 1
        features.append({**f, "properties": props})

    # Preview and export consume the same typed profile decisions.  Keep
    # omitted objects in the response so the UI can explain them rather than
    # making disabled categories disappear without a reason.
    preview_scene = _scene_for_profile(
        Scene.from_geojson({"type": "FeatureCollection", "features": features}),
        effective_profile, mm_per_m,
    )
    features = preview_scene.to_geojson()["features"]
    # Every feature carries the same inclusion answer the summary and export
    # use, including switches the mesher applies itself.
    reports = evaluate_scene(preview_scene, effective_profile, mm_per_m)
    for feature, report in zip(features, reports):
        feature["properties"]["inclusion"] = inclusion_of(report)
    decision_summary = build_decision_summary(
        preview_scene, effective_profile, reports,
        dem_resolution_m=dem_grid_spacing_m(bbox_m, grid_points(effective_profile)), mm_per_m=mm_per_m,
        print_size_mm=(req.patch.width_m * mm_per_m, req.patch.height_m * mm_per_m),
    )
    # The preview reports the same flat-sea and lake-level terrain as export,
    # not the raw DEM with its bathymetry.
    layers = effective_profile.layers
    dem_points, terrain_conditioning, building_plan, _defaults = condition_dem(
        bbox_m, dem_points, preview_scene, effective_profile.mesh_settings(mm_per_m),
        include_buildings=layers.buildings, include_water=layers.water,
        include_sea=layers.sea, include_lakes=layers.lakes,
        include_rivers=layers.rivers,
    )
    # The export's building geometry (pads, roofs, thickening) for the viewer.
    progress.stage("buildings")
    building_geometry = None
    if layers.buildings and building_plan is not None:
        building_geometry = viewer_buildings(
            bbox_m, dem_points, building_plan,
            tuple(feature for feature in preview_scene.features if feature.is_renderable),
            effective_profile.mesh_settings(mm_per_m), mm_per_m,
        )
    # Land cover: the same regions and terrain material export uses.
    progress.stage("landcover")
    landcover = None
    if layers.landcover and layers.terrain:
        plan = plan_landcover(
            preview_scene, patch_outline(req.patch), effective_profile,
            covered=covered_ground(
                bbox_m, preview_scene, effective_profile.mesh_settings(mm_per_m), layers),
        )
        landcover = regions_geojson(plan)
    buildings = sum(1 for f in features
                    if is_building(f.get("properties", {}).get("tags", {}) or {}))
    building_parts = sum(
        1 for f in features
        if is_building_part(f.get("properties", {}).get("tags", {}) or {})
    )
    roads = sum(1 for f in features if (f.get("properties", {})
                                        .get("tags", {}) or {}).get("highway"))
    water = sum(
        1 for f in features
        if (
            ((f.get("properties", {}).get("tags", {}) or {}).get("natural")
             in ("water", "coastline"))
            or (f.get("properties", {}).get("tags", {}) or {}).get("water")
            or (f.get("properties", {}).get("tags", {}) or {}).get("waterway")
            or ((f.get("properties", {}).get("tags", {}) or {}).get("landuse")
                == "reservoir")
        )
    )

    body = {
        "patch": req.patch.model_dump(mode="json"),
        "bbox": {"west": west, "south": south, "east": east, "north": north},
        "area_m2": round(bbox_m.area_m2, 2),
        "lod": bbox_m.lod,
        "dem_resolution_m": dem_grid_spacing_m(bbox_m, grid_points(effective_profile)),
        "osm_features": {"type": "FeatureCollection", "features": features},
        "dem_points": dem_points,
        "buildings_mesh": building_geometry,
        "landcover": landcover,
        "height_stats": stats_by_src,
        "stats": {
            "buildings": buildings,
            "building_parts": building_parts,
            "roads": roads,
            "water": water,
            "feature_families": osm.get("diagnostics", {}).get("families", {}),
            "landuse": sum(
                1 for f in features
                if (f.get("properties", {}).get("tags", {}) or {}).get("landuse")
            ),
            "osm_diagnostics": osm.get("diagnostics", {}),
            **terrain_conditioning,
            "elapsed_s": round(time.time() - t0, 3),
        },
        "effective_profile": effective_profile.model_dump(mode="json"),
        "decision_summary": decision_summary,
        "mm_per_m": mm_per_m,
    }
    state.cache.put(cache_key, body, settings.cache_ttl_extract_s)
    return body


@app.post("/export", response_model=models.ExportResponse)
def export(req: models.ExportRequest):
    """Render terrain + buildings into 3MF/STL/OBJ and serve a download URL."""
    return models.ExportResponse(**_run_export(req))


def _exaggerated(dem_points, profile: RenderProfile):
    if profile.terrain.elevation_mode == "flat":
        return dem_points
    return exaggerate_dem(
        dem_points, profile.relief.vertical_exaggeration,
        datum_m=profile.terrain.sea_level_offset_m,
    )


# Profile values only the finishing step (shape, edge, hollow base, frame,
# labels, tiles) and the decision summary read: changing them, or the title,
# reuses the built model. Profile name and description change nothing.
_FINISHING_ONLY = {
    "name": None, "description": None, "labels": None, "tiling": None,
    "printer": {"bed_width_mm", "bed_depth_mm"},
    "base": {"edge", "chamfer_mm", "hollow", "hollow_wall_mm", "vents", "vent_size_mm"},
}


def model_profile_json(profile: RenderProfile) -> str:
    """The profile as the model build sees it (without finishing-only values)."""
    document = profile.model_dump(mode="json")
    for section, fields in _FINISHING_ONLY.items():
        if fields is None:
            document.pop(section, None)
        else:
            for name in fields:
                document[section].pop(name, None)
    return json.dumps(document, sort_keys=True)


def _cache_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _build_export_mesh(req: models.ExportRequest):
    """Build (or reuse) the finished mesh and stats for an export request.

    Two caches: finished models by every input, and built models before
    finishing by the inputs the build reads, so a new title, frame, label or
    tiling only runs the finishing step again.
    """
    state: _State = app.state.pp
    lod = req.lod or lod_for_scale(req.mm_per_m)
    _check_patch_size(req.patch)
    effective_profile = resolve_profile(req.profile)
    mm_per_m = req.mm_per_m
    common = (req.patch.model_dump_json(), lod, repr(float(mm_per_m)))
    key = _cache_key(*common, effective_profile.model_dump_json(), req.title or "")
    cached = state.meshes.get(key)
    if cached is not None:
        progress.stage("assembly", cached=True)
        progress.stage("finishing", cached=True)
        finished, stats = cached
        return finished, {**stats, "mesh_cache_hit": True, "model_key": key}

    model_key = _cache_key(*common, model_profile_json(effective_profile))
    model = state.models.get(model_key)
    model_reused = model is not None
    if model_reused:
        progress.stage("assembly", cached=True)
    else:
        model = _build_model(req, lod, effective_profile)
        state.models.put(model_key, model)
    mesh, build_stats, render_scene, landcover_plan, dem_resolution_m = model

    stats = dict(build_stats)
    stats["model_cache_hit"] = model_reused
    stats["part_display"] = export_part_display(effective_profile, landcover_plan)
    stats["effective_profile"] = effective_profile.model_dump(mode="json")
    stats["decision_summary"] = build_decision_summary(
        render_scene, effective_profile,
        dem_resolution_m=dem_resolution_m, mm_per_m=mm_per_m,
        print_size_mm=(req.patch.width_m * mm_per_m, req.patch.height_m * mm_per_m),
    )
    progress.stage("finishing")
    with recording() as finishing_errors:
        finished = finish(
            mesh, profile=effective_profile, shape=req.patch.shape,
            width_mm=req.patch.width_m * mm_per_m, height_mm=req.patch.height_m * mm_per_m,
            ctx={
                "title": req.title, "lat": req.patch.center.lat, "lon": req.patch.center.lon,
                "rotation_deg": req.patch.rotation_deg, "mm_per_m": mm_per_m,
                "denominator": int(round(1000.0 / mm_per_m)),
            },
        )
    stats["geometry_errors"] = merge_reports(
        stats.get("geometry_errors") or empty_report(), finishing_errors.report())
    mesh = finished.assembled
    stats["finishing"] = finished.report
    stats["tile_count"] = len(finished.tiles)
    if finished.tiles and len(finished.tiles) > 1:
        stats["total_triangles"] = int(sum(len(t.faces) for _n, t in finished.tiles))
    elif not mesh.is_empty:
        stats["total_triangles"] = int(len(mesh.faces))
    bounds = mesh.bounds if not mesh.is_empty else None
    stats["model_size_mm"] = (
        [round(float(v), 2) for v in (bounds[1] - bounds[0])]
        if bounds is not None else None
    )
    reporter = progress.current()
    if reporter is not None:
        stats["build_timings_s"] = reporter.timings()
    stats["mesh_cache_hit"] = False
    stats["model_key"] = key
    state.meshes.put(key, (finished, stats))
    return finished, stats


def _build_model(req: models.ExportRequest, lod: str, effective_profile: RenderProfile):
    """The model before finishing: ``(mesh, stats, scene, landcover plan,
    DEM resolution)``. Its stats include the geometry errors it recovered from."""
    with recording() as errors:
        model = _build_model_stages(req, lod, effective_profile)
    model[1]["geometry_errors"] = errors.report()
    return model


def _build_model_stages(req: models.ExportRequest, lod: str, effective_profile: RenderProfile):
    state: _State = app.state.pp
    query_bbox = patch_metrics(req.patch, lod)
    bbox_m = axis_aligned_patch_metrics(req.patch, lod)
    spacing = dem_grid_spacing_m(query_bbox, grid_points(effective_profile))
    query_bbox = replace(query_bbox, grid_spacing_m=spacing)
    bbox_m = replace(bbox_m, grid_spacing_m=spacing)
    mm_per_m = req.mm_per_m

    progress.stage("osm")
    try:
        osm = state.osm.query(query_bbox, **osm_request(effective_profile, query_bbox, req.mm_per_m))
    except OSMSourceUnavailable as exc:
        raise HTTPException(503, f"OSM unavailable — {exc}")
    progress.stage("dem")
    dem_points = (
        flat_grid(bbox_m)
        if effective_profile.terrain.elevation_mode == "flat"
        else state.dem.sample_grid(query_bbox, max_points=grid_points(effective_profile))
    )
    if not dem_points:
        raise HTTPException(
            503,
            "No terrain data here — add a region that covers this patch on "
            "the Regions page.",
        )
    dem_points = _exaggerated(dem_points, effective_profile)
    progress.stage("prepare")
    osm, dem_points = normalise_patch_data(req.patch, osm, dem_points)
    layers = effective_profile.layers
    render_scene = _scene_for_profile(
        Scene.from_geojson(osm), effective_profile, mm_per_m)
    render_defaults = effective_profile.mesh_settings(mm_per_m)
    landcover_plan, landcover_stats, render_defaults = _export_landcover(
        req, bbox_m, render_scene, effective_profile, render_defaults)
    try:
        mesh, stats = build_full_mesh(
            bbox_m, dem_points, render_scene, scale=mm_per_m,
            include_terrain=layers.terrain, include_buildings=layers.buildings,
            include_roads=layers.roads, include_water=layers.water,
            include_sea=layers.sea, include_rivers=layers.rivers,
            include_lakes=layers.lakes, include_railways=layers.railways,
            include_walls=layers.walls, include_structures=layers.structures,
            surface_depth_mode=effective_profile.base.insert_depth_mode,
            surface_depth_m=effective_profile.insert_depth_m(mm_per_m),
            render_defaults=render_defaults,
        )
    except SingleSolidError as exc:
        raise HTTPException(
            422,
            {"message": str(exc), "mesh_validation": exc.report},
        ) from exc
    stats["mm_per_m"] = mm_per_m
    stats["landcover"] = landcover_stats
    stats["vertical_exaggeration"] = effective_profile.relief.vertical_exaggeration
    stats["base_thickness_mm"] = effective_profile.base.thickness_mm
    stats["elevation_mode"] = effective_profile.terrain.elevation_mode
    stats["scale_denominator"] = round(1000.0 / mm_per_m, 6)
    stats["osm_diagnostics"] = osm.get("diagnostics", {})
    return mesh, stats, render_scene, landcover_plan, spacing


def _export_landcover(req, bbox_m, scene: Scene, profile: RenderProfile,
                      render_defaults: MeshSettings):
    """Plan land cover in export's frame and add its insets to ``render_defaults``.

    The plan is made once for the whole patch, before tiling, with the same
    rules as /extract. Returns ``(plan, stats, settings with the insets)``.
    """
    layers = profile.layers
    if not (layers.landcover and layers.terrain):
        return None, {"enabled": False}, render_defaults
    if render_defaults.assembly_mode == "single_watertight_solid":
        # One merged solid has no separate parts to colour.
        return None, {"enabled": False, "reason": "single_solid"}, render_defaults
    progress.stage("landcover")
    outline = patch_outline(req.patch, rotated=False)
    covered = covered_ground(bbox_m, scene, render_defaults, layers)
    plan = plan_landcover(scene, outline, profile, covered=covered)
    gap_m = float(render_defaults.assembly_horizontal_gap_mm) / req.mm_per_m
    insets, report = inset_geometries(
        plan, profile, covered=covered,
        buildings=building_footprints(scene) if layers.buildings else None,
        minimum_width_m=float(render_defaults.minimum_wall_m or 0.0),
        building_gap_m=gap_m,
    )
    return (plan, {"enabled": True, **plan.stats, "insets": report},
            dataclasses.replace(render_defaults, landcover_insets=insets))


def prune_exports(max_age_s: float | None = None) -> dict:
    """Delete exported files older than ``max_age_s`` (default
    ``settings.exports_keep_s``; 0 deletes them all)."""
    max_age_s = settings.exports_keep_s if max_age_s is None else max_age_s
    cutoff = time.time() - max_age_s
    deleted = freed = 0
    for path in settings.downloads_dir.iterdir():
        try:
            info = path.stat()
            if path.is_file() and info.st_mtime <= cutoff:
                path.unlink()
                deleted += 1
                freed += info.st_size
        except FileNotFoundError:
            continue
    return {"deleted": deleted, "freed_bytes": freed}


def _run_export(req: models.ExportRequest) -> dict:
    finished, stats = _build_export_mesh(req)
    progress.stage("write")
    prune_exports()
    job_id = uuid.uuid4().hex[:12]
    profile = resolve_profile(req.profile)
    display = stats["part_display"]
    # Filament slots mean nothing to a resin slicer.
    options = {
        "part_colors": {part: item["color"] for part, item in display.items()},
        "part_extruders": None if profile.printer.is_resin()
        else {part: item["extruder"] for part, item in display.items()},
        "part_names": {part: item["name"] for part, item in display.items()},
    }
    if len(finished.tiles) == 1 and not finished.extras:
        path, size = export_to_file(
            finished.tiles[0][1], fmt=req.format, out_dir=settings.downloads_dir,
            job_id=job_id, **options,
        )
    else:
        path, size = _export_tiles(finished, req.format, job_id, options)
    logger.info("/export %s → %s (%d bytes)", job_id, path, size)
    return {
        "job_id": job_id,
        "download_url": f"/downloads/{path.name}",
        "filename": path.name,
        "bytes": size,
        "stats": stats,
    }


def _export_tiles(finished, fmt: str, job_id: str, options: dict):
    """Zip one file per tile (plus pins and an assembly README)."""
    import tempfile
    import zipfile

    settings.downloads_dir.mkdir(parents=True, exist_ok=True)
    path = settings.downloads_dir / f"{job_id}.zip"
    with tempfile.TemporaryDirectory() as tmp, \
            zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        items = [(f"tile_{name}", mesh) for name, mesh in finished.tiles]
        items += list(finished.extras.items())
        for name, mesh in items:
            progress.checkpoint()
            file_path, _size = export_to_file(mesh, fmt=fmt, out_dir=Path(tmp), job_id=name, **options)
            archive.write(file_path, f"{name}.{fmt}")
        if finished.readme:
            archive.writestr("README.txt", finished.readme)
    return path, path.stat().st_size


@app.get("/models/{key}/mesh.bin")
def model_mesh(key: str):
    """The built mesh of a recent export, for the 3D viewer.

    Little-endian: ``b"PPM1"``, uint32 vertex count, uint32 face count,
    float32 xyz per vertex (mm), uint32 vertex indices per face, uint8 rgb per
    face (the part colours used in 3MF).  Only meshes still in the in-memory
    cache are available.
    """
    import numpy as np

    state: _State = app.state.pp
    cached = state.meshes.get(key) if re.fullmatch(r"[0-9a-f]{64}", key) else None
    if cached is None:
        raise HTTPException(404, "model is no longer cached; generate it again")
    mesh = cached[0].assembled
    vertices = np.ascontiguousarray(mesh.vertices, dtype="<f4")
    faces = np.ascontiguousarray(mesh.faces, dtype="<u4")
    colors = np.asarray(mesh.visual.face_colors, dtype=np.uint8)
    if len(colors) != len(faces):
        colors = np.tile(np.array([112, 154, 86, 255], dtype=np.uint8), (len(faces), 1))
    # Show each part in the colour the files give it (land-cover materials,
    # the terrain's material), not its identity colour.
    colors = colors.copy()
    identity = colors[:, :3].copy()
    for part, item in (cached[1].get("part_display") or {}).items():
        if part not in PART_COLORS:
            continue
        rgb = np.array([int(item["color"][i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)
        colors[np.all(identity == np.array(PART_COLORS[part][:3], dtype=np.uint8), axis=1), :3] = rgb
    body = b"".join((
        b"PPM1",
        np.array([len(vertices), len(faces)], dtype="<u4").tobytes(),
        vertices.tobytes(), faces.tobytes(),
        np.ascontiguousarray(colors[:, :3]).tobytes(),
    ))
    return Response(body, media_type="application/octet-stream",
                    headers={"Cache-Control": "no-store"})


# ── Background jobs ──────────────────────────────────────────────────────
@app.post("/jobs/extract", response_model=models.JobStatus)
def start_extract_job(req: models.ExtractRequest) -> dict:
    """Start an extract in the background; poll ``GET /jobs/{id}``."""
    state: _State = app.state.pp
    return state.jobs.submit("extract", lambda: _run_extract(req)).to_dict()


@app.post("/jobs/export", response_model=models.JobStatus)
def start_export_job(req: models.ExportRequest) -> dict:
    """Start an export in the background; poll ``GET /jobs/{id}``."""
    state: _State = app.state.pp
    return state.jobs.submit("export", lambda: _run_export(req)).to_dict()


@app.get("/jobs/{job_id}", response_model=models.JobStatus)
def job_status(job_id: str) -> dict:
    state: _State = app.state.pp
    return state.jobs.get(job_id).to_dict()


@app.delete("/jobs/{job_id}", response_model=models.JobStatus)
def cancel_job(job_id: str) -> dict:
    """Cancel a job: it reports ``cancelled`` at once and its thread is interrupted."""
    state: _State = app.state.pp
    return state.jobs.cancel(job_id).to_dict()


@app.get("/downloads/{name}")
def download(name: str, as_: str | None = Query(None, alias="as")):
    """Serve an exported file; ``as`` sets the name the browser saves it under."""
    # Sanitise: only allow simple filenames
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "invalid filename")
    full = (settings.downloads_dir / Path(name)).resolve()
    if not str(full).startswith(str(settings.downloads_dir.resolve())) or \
            not full.exists():
        raise HTTPException(404, "not found")
    saved_as = name
    if as_:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+|\.{2,}", "-", as_)
        cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-")[:120]
        if cleaned and Path(cleaned).suffix.lower() == full.suffix.lower():
            saved_as = cleaned
    return FileResponse(str(full), filename=saved_as)


# ── Static frontend ──────────────────────────────────────────────────────
_static_dir = Path(__file__).resolve().parent.parent / "static"
if _static_dir.exists():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")


def main() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port,
                log_level="info")


if __name__ == "__main__":
    main()
