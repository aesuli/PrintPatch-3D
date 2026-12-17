"""Tests for bbox and rotated patch geometry."""
from types import SimpleNamespace

import pytest

from app.services.geo import (BBoxMetrics, axis_aligned_patch_metrics, lod_for_scale,
                              normalise_patch_data, patch_metrics)

def test_area_m2_positive():
    m = BBoxMetrics.from_bbox(-0.127, 51.500, -0.126, 51.501)
    assert m.area_m2 > 0
    assert m.width_m > 0
    assert m.height_m > 0
    assert m.diagonal_m > max(m.width_m, m.height_m) - 1e-6


def _patch(rotation_deg=0):
    return SimpleNamespace(
        center=SimpleNamespace(lon=10.0, lat=45.0),
        width_m=200.0, height_m=100.0, rotation_deg=rotation_deg,
    )


def test_rotated_patch_uses_larger_query_envelope_but_keeps_patch_area():
    north_aligned = patch_metrics(_patch(0))
    diagonal = patch_metrics(_patch(45))

    assert diagonal.east - diagonal.west > north_aligned.east - north_aligned.west
    assert diagonal.north - diagonal.south > north_aligned.north - north_aligned.south
    assert diagonal.area_m2 == pytest.approx(20_000)
    assert diagonal.diagonal_m == pytest.approx((200 ** 2 + 100 ** 2) ** 0.5)


def test_normalisation_maps_rotated_width_axis_to_model_x_axis():
    patch = _patch(90)
    # At 90° clockwise, the patch's positive width axis points south.
    south = patch.center.lat - 50 / 6_371_000 * 180 / 3.141592653589793
    osm = {"features": [{"geometry": {"type": "Point", "coordinates": [10, south]}}]}
    transformed, _ = normalise_patch_data(patch, osm, [])
    lon, lat = transformed["features"][0]["geometry"]["coordinates"]
    aligned = axis_aligned_patch_metrics(patch)

    assert lon > patch.center.lon
    assert lat == pytest.approx(patch.center.lat)
    assert aligned.width_m == 200


@pytest.mark.parametrize("denominator, lod", [
    (1_000, "high"), (10_000, "high"), (10_001, "med"), (25_000, "med"),
    (25_001, "low"), (250_000, "low"),
])
def test_detail_follows_the_print_scale(denominator, lod):
    assert lod_for_scale(1000 / denominator) == lod


def test_feature_step_follows_the_terrain_grid_only_when_it_is_coarse():
    from dataclasses import replace
    from app.services.geo import feature_step_m
    bbox = BBoxMetrics.from_bbox(9.0, 39.0, 9.01, 39.01, "low")
    assert feature_step_m(bbox, 5.0) == 5.0  # spacing unknown
    assert feature_step_m(replace(bbox, grid_spacing_m=30.0), 5.0) == 5.0
    assert feature_step_m(replace(bbox, grid_spacing_m=60.0), 5.0) == 5.0
    assert feature_step_m(replace(bbox, grid_spacing_m=200.0), 5.0) == 100.0
