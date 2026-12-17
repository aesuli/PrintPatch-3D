"""Pydantic models for the public API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .render_profiles import RenderProfile

LOD = Literal["high", "med", "low"]


class BBox(BaseModel):
    west: float
    south: float
    east: float
    north: float


class GeoPoint(BaseModel):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(gt=-90, lt=90)


class Patch(BaseModel):
    center: GeoPoint
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    rotation_deg: float = Field(ge=0, lt=360)
    # Circle and hexagon patches are cut from the width × height box: the
    # largest centred circle, or flat-topped hexagon, that fits in it.
    shape: Literal["rectangle", "circle", "hexagon"] = "rectangle"


class SavedPatch(BaseModel):
    """A saved patch: its area and the print choices kept with it."""
    name: str = Field(min_length=1, max_length=120)
    title: str = Field(default="", max_length=80)
    scale_denominator: float | None = Field(default=None, gt=0)
    lod: LOD | None = None
    patch: Patch


class ExtractRequest(BaseModel):
    patch: Patch
    lod: LOD | None = None  # from the print scale (mm_per_m) if omitted
    profile: RenderProfile | None = None
    # Print values in the profile (mm) are converted with the print scale.
    mm_per_m: float = Field(default=1.0, gt=0, le=1000)


class FeatureCollectionIn(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[dict[str, Any]] = []


class EstimatePart(BaseModel):
    family: str
    label: str
    count: int
    seconds: int


class EstimateResponse(BaseModel):
    grid_points: int
    grid_spacing_m: float
    counts: dict[str, int]
    preview_s: int
    build_s: int
    level: Literal["ok", "long", "very_long"]
    parts: list[EstimatePart]


class ExtractResponse(BaseModel):
    patch: Patch
    bbox: BBox
    area_m2: float
    lod: LOD
    dem_resolution_m: float
    osm_features: dict[str, Any]
    dem_points: list[dict[str, float]]
    # The export's building geometry for the viewer (see viewer_buildings).
    buildings_mesh: dict[str, Any] | None = None
    # Land-cover regions per material and the terrain material (landcover.py).
    landcover: dict[str, Any] | None = None
    height_stats: dict[str, int]
    stats: dict[str, Any]
    effective_profile: dict[str, Any] | None = None
    decision_summary: dict[str, Any] | None = None


class BuiltinProfile(BaseModel):
    id: str
    name: str
    description: str
    profile: dict[str, Any]


class ProfileCatalogue(BaseModel):
    schema_version: int
    profiles: list[BuiltinProfile]


class ValidatedProfile(BaseModel):
    profile: dict[str, Any]
    name_is_builtin: bool = False


class ExportRequest(BaseModel):
    patch: Patch
    lod: LOD | None = None  # from the print scale (mm_per_m) if omitted
    format: Literal["stl", "obj", "3mf"] = "stl"
    profile: RenderProfile | None = None
    mm_per_m: float = Field(default=1.0, gt=0, le=1000)
    title: str | None = Field(default=None, max_length=80)


class ExportResponse(BaseModel):
    job_id: str
    download_url: str
    filename: str
    bytes: int
    stats: dict[str, Any]


class JobStage(BaseModel):
    id: str
    label: str
    status: Literal["pending", "running", "done"]
    seconds: float | None = None
    done: int | None = None
    total: int | None = None
    cached: bool = False


class JobStatus(BaseModel):
    job_id: str
    kind: Literal["extract", "export"]
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    elapsed_s: float | None = None
    stage: str | None = None
    progress: float = 0.0
    stages: list[JobStage] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
