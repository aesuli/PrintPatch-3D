import app.main as main
from app.services.geo import BBoxMetrics
from app.services.geometry_errors import (DROPPED, FALLBACK, MAX_EXAMPLES, empty_report,
                                          merge_reports, record, recording)
from app.services.structures import build_wall_mesh
from tests.test_jobs import _export


def _way(osm_id):
    return {"properties": {"osm_type": "way", "osm_id": osm_id}}


def test_record_outside_a_build_only_logs():
    record("walls", ValueError("bad ring"), _way(1))
    with recording() as errors:
        pass
    assert errors.report() == empty_report()


def test_errors_are_counted_per_stage_and_outcome():
    with recording() as errors:
        record("walls", ValueError("bad ring"), _way(1))
        record("walls", ValueError("bad ring"), _way(1))  # the same feature again
        record("walls", ValueError("bad ring"), _way(2))
        record("terrain", RuntimeError("union at 1 2"), outcome=FALLBACK)
        record("terrain", RuntimeError("union at 1 2"), outcome=FALLBACK)  # the same place again
        record("terrain", RuntimeError("union at 3 4"), outcome=FALLBACK)
    report = errors.report()
    assert report[DROPPED] == 2 and report[FALLBACK] == 2
    assert report["by_stage"] == {"terrain": {DROPPED: 0, FALLBACK: 2},
                                  "walls": {DROPPED: 2, FALLBACK: 0}}
    assert report["examples"][0] == {"stage": "walls", "outcome": DROPPED,
                                     "feature": "way/1", "reason": "ValueError: bad ring"}


def test_examples_are_capped_and_reports_merge():
    with recording() as first:
        for osm_id in range(MAX_EXAMPLES + 5):
            record("buildings", ValueError("x"), _way(osm_id))
    with recording() as second:
        record("finishing", ValueError("y"))
    merged = merge_reports(first.report(), second.report())
    assert merged[DROPPED] == MAX_EXAMPLES + 6
    assert len(merged["examples"]) == MAX_EXAMPLES
    assert merged["by_stage"]["finishing"] == {DROPPED: 1, FALLBACK: 0}


def test_a_wall_shapely_rejects_is_recorded_as_left_out():
    bbox = BBoxMetrics(west=0.0, south=0.0, east=0.01, north=0.01, width_m=1000,
                       height_m=1000, diagonal_m=1414, area_m2=1e6, lod="high", dem_res_m=30)
    wall = {"properties": {"osm_type": "way", "osm_id": 42, "tags": {"barrier": "wall"}},
            "geometry": {"type": "Polygon", "coordinates": [[[0.001, 0.001], [0.002, 0.002]]]}}
    with recording() as errors:
        assert build_wall_mesh(wall, bbox, [{"lon": 0.005, "lat": 0.005, "elev": 0.0}], 0.0) is None
    [example] = errors.report()["examples"]
    assert example["stage"] == "walls" and example["feature"] == "way/42"
    assert example["outcome"] == DROPPED


def test_export_stats_report_errors_from_the_build_and_from_finishing(client, monkeypatch):
    build, finish = main.build_full_mesh, main.finish

    def broken_build(*args, **kwargs):
        record("walls", ValueError("bad ring"), _way(7))
        return build(*args, **kwargs)

    def broken_finish(*args, **kwargs):
        record("finishing", ValueError("clip"), outcome=FALLBACK)
        return finish(*args, **kwargs)

    monkeypatch.setattr(main, "build_full_mesh", broken_build)
    monkeypatch.setattr(main, "finish", broken_finish)
    first = _export(client)["result"]["stats"]["geometry_errors"]
    assert first[DROPPED] == 1 and first[FALLBACK] == 1
    assert {e["feature"] for e in first["examples"]} == {"way/7", None}

    # A new title reuses the model: its errors still show, with the new finishing's.
    again = _export(client, title="Again")["result"]["stats"]
    assert again["model_cache_hit"] is True
    assert again["geometry_errors"][DROPPED] == 1 and again["geometry_errors"][FALLBACK] == 1
