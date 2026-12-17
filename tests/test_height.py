"""Tests for the height-estimation fallback chain (acceptance criterion 4)."""
import pytest

from app.services.height import estimate_height, estimate_min_height


def test_explicit_height_tag_wins():
    h, src = estimate_height({"building": "house", "height": "12.5"})
    assert h == 12.5
    assert src == "height"


def test_explicit_height_parses_osm_units():
    h, src = estimate_height({"building": "house", "height": "32'10\""})
    assert h == pytest.approx(10.0076)
    assert src == "height"


def test_standard_height_wins_over_legacy_spelling():
    h, src = estimate_height({
        "building": "house", "height": "10", "building:height": "20",
    })
    assert h == 10
    assert src == "height"


def test_legacy_height_is_compatibility_fallback():
    h, src = estimate_height({"building": "house", "building:height": "12.5"})
    assert h == 12.5
    assert src == "building:height_legacy"


def test_levels_house_floor_2_9():
    h, src = estimate_height({"building": "house", "building:levels": "3"})
    assert h == 3 * 2.9
    assert src == "building:levels"


def test_levels_commercial_floor_3_5():
    h, src = estimate_height({"building": "commercial", "building:levels": "5"})
    assert h == 5 * 3.5
    assert src == "building:levels"


def test_typology_default_house():
    h, src = estimate_height({"building": "house"})
    assert h == 5.5
    assert src == "typology_default"


def test_typology_default_apartments():
    h, src = estimate_height({"building": "apartments"})
    assert h == 15.0
    assert src == "typology_default"


def test_global_fallback_untagged():
    h, src = estimate_height({})
    assert h == 6.0
    assert src == "default"


def test_bad_height_tag_falls_through_to_default():
    h, src = estimate_height({"building": "house", "height": "n/a"})
    assert h == 5.5
    assert src == "typology_default"


def test_bad_levels_falls_through():
    h, src = estimate_height({"building": "apartments", "building:levels": "x"})
    assert h == 15.0
    assert src == "typology_default"


@pytest.mark.parametrize("levels", ["1.5", "0", "-1", "2;3"])
def test_non_integer_or_non_positive_levels_fall_through(levels):
    h, src = estimate_height({"building": "apartments", "building:levels": levels})
    assert h == 15.0
    assert src == "typology_default"


def test_explicit_min_height_parses_units():
    height, source = estimate_min_height({"min_height": "10 ft"})
    assert height == pytest.approx(3.048)
    assert source == "min_height"


def test_min_level_uses_building_floor_height():
    height, source = estimate_min_height({
        "building": "house", "building:min_level": "2",
    })
    assert height == pytest.approx(5.8)
    assert source == "building:min_level"


def test_invalid_min_level_falls_back_to_ground():
    assert estimate_min_height({"building:min_level": "1.5"}) == (0.0, "ground")
