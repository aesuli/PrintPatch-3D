"""Tests for shared OpenStreetMap measurement parsing."""
import pytest

from app.services.measurements import parse_osm_gauge, parse_osm_length


@pytest.mark.parametrize(
    ("raw", "metres"),
    [
        (12, 12.0),
        ("12.5", 12.5),
        ("4 m", 4.0),
        ("250 cm", 2.5),
        ("1200 mm", 1.2),
        ("10 ft", 3.048),
        ("6'2\"", 1.8796),
        ('8"', 0.2032),
    ],
)
def test_parse_osm_length(raw, metres):
    assert parse_osm_length(raw) == pytest.approx(metres)


@pytest.mark.parametrize(
    "raw", [None, True, "", "0", "-3", "3,5", "3;4", "3-4", "unknown"]
)
def test_parse_osm_length_rejects_ambiguous_or_invalid_values(raw):
    assert parse_osm_length(raw) is None


@pytest.mark.parametrize(
    ("raw", "metres"),
    [(1435, 1.435), ("1000", 1.0), ("1.435 m", 1.435), ("760 mm", 0.76)],
)
def test_parse_osm_gauge_uses_millimetres_by_default(raw, metres):
    assert parse_osm_gauge(raw) == pytest.approx(metres)


@pytest.mark.parametrize("raw", [None, "1435;1520", "unknown", "100", "5000"])
def test_parse_osm_gauge_rejects_ambiguous_or_implausible_values(raw):
    assert parse_osm_gauge(raw) is None
