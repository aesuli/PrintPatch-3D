"""Shared fixtures and path setup for the test suite."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.services.dem import DEMSource
from app.services.osm import OSMSource
from tests.helpers import API_BUILDING, API_DEM, API_ROAD


@pytest.fixture()
def tmp_cache_dir(tmp_path):
    return tmp_path / "cache"


@pytest.fixture()
def client(monkeypatch, tmp_path):
    """The app with a temporary cache, serving the API test patch's data."""
    monkeypatch.setattr(
        main, "settings", replace(main.settings, cache_dir=tmp_path / "cache",
                                  regions_dir=tmp_path / "regions",
                                  dem_tiles_dir=tmp_path / "dem",
                                  downloads_dir=tmp_path / "downloads",
                                  library_dir=tmp_path / "library")
    )
    (tmp_path / "downloads").mkdir()
    # An already-saved, empty patch list: the app does not seed its default places.
    (tmp_path / "library").mkdir()
    (tmp_path / "library" / "patches.json").write_text("[]")
    monkeypatch.setattr(OSMSource, "_query_source",
                        lambda self, bbox, want: [API_BUILDING, API_ROAD])
    monkeypatch.setattr(DEMSource, "sample_grid",
                        lambda self, bbox, resolution_m=None, **_: API_DEM)
    with TestClient(main.app) as c:
        yield c
