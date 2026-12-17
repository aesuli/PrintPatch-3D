"""The local OSM store: import from an extract, query like Overpass."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.services.osm import OSMSource
from app.services.osm_store import OSMStore, _decode, _encode, import_pbf, rule

pytest.importorskip("osmium")

# A 0.01° box at (10, 45). Node ids: 1-99 inside, 100+ outside.
_OSM = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6" generator="test">
  <node id="1" lat="45.002" lon="10.002"/>
  <node id="2" lat="45.002" lon="10.004"/>
  <node id="3" lat="45.004" lon="10.004"/>
  <node id="4" lat="45.004" lon="10.002"/>
  <node id="5" lat="45.005" lon="10.005"><tag k="man_made" v="chimney"/></node>
  <node id="6" lat="45.006" lon="10.006"><tag k="natural" v="tree"/></node>
  <node id="7" lat="45.007" lon="10.007"><tag k="place" v="village"/>
    <tag k="name" v="Sant'Andrea"/><tag k="name:en" v="Saint Andrew"/></node>
  <node id="8" lat="45.300" lon="10.300"><tag k="place" v="city"/>
    <tag k="name" v="Città Bella"/></node>
  <node id="9" lat="45.008" lon="10.001"><tag k="natural" v="peak"/>
    <tag k="name" v="Monte Bello"/></node>
  <node id="100" lat="44.990" lon="9.990"/>
  <node id="101" lat="44.990" lon="10.020"/>
  <node id="102" lat="45.020" lon="10.020"/>
  <node id="103" lat="45.020" lon="9.990"/>
  <node id="104" lat="45.005" lon="9.995"/>
  <node id="105" lat="45.005" lon="10.015"/>
  <node id="106" lat="44.995" lon="10.015"/>
  <node id="107" lat="44.995" lon="10.012"/>
  <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/></way>
  <way id="11"><nd ref="104"/><nd ref="105"/><tag k="highway" v="residential"/>
    <tag k="name" v="Via Bella"/></way>
  <way id="12"><nd ref="106"/><nd ref="107"/><tag k="highway" v="residential"/>
    <tag k="name" v="Via Bella"/></way>
  <way id="13"><nd ref="100"/><nd ref="101"/><nd ref="102"/><nd ref="103"/><nd ref="100"/>
    <tag k="landuse" v="forest"/></way>
  <way id="14"><nd ref="104"/><nd ref="105"/><nd ref="106"/><nd ref="104"/></way>
  <way id="15"><nd ref="1"/><nd ref="3"/><tag k="highway" v="motorway_link"/>
    <tag k="name" v="Ramp"/></way>
  <way id="16"><nd ref="104"/><nd ref="105"/><tag k="waterway" v="stream"/></way>
  <relation id="20"><member type="way" ref="14" role="outer"/>
    <member type="node" ref="5" role="label"/>
    <tag k="type" v="multipolygon"/><tag k="natural" v="water"/>
    <tag k="name" v="Lago Bello"/></relation>
  <relation id="21"><member type="way" ref="10" role="outline"/>
    <tag k="type" v="building"/></relation>
  <relation id="22"><member type="way" ref="11" role=""/>
    <tag k="type" v="route"/><tag k="route" v="bus"/></relation>
</osm>
"""

_FULL = ("buildings", "roads", "water", "landuse", "railways", "structures")
_IMPORT = _FULL + ("places",)


class _Box:
    west, south, east, north = 10.0, 45.0, 10.01, 45.01
    diagonal_m = 1_300.0


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> OSMStore:
    root = tmp_path_factory.mktemp("store")
    source = root / "extract.osm"
    source.write_text(_OSM)
    out = root / "osm.sqlite"
    stats = import_pbf(source, out, OSMSource._query_rules(None, _IMPORT), root / "work")
    assert stats["relations"] == 2  # the bus route is not kept
    assert not (root / "work" / "filtered.osm.pbf").exists()
    return OSMStore(out)


def _ids(elements):
    return [(e["type"], e["id"]) for e in elements]


def test_query_returns_overpass_elements_in_overpass_order(store):
    elements = store.query(OSMSource._query_rules(_Box(), _FULL))
    assert _ids(elements) == [
        ("node", 5), ("way", 10), ("way", 11), ("way", 15), ("way", 16),
        ("relation", 20), ("relation", 21),
    ]
    chimney, building = elements[0], elements[1]
    assert chimney == {"type": "node", "id": 5, "lat": 45.005, "lon": 10.005,
                       "tags": {"man_made": "chimney"}}
    assert building["tags"] == {"building": "yes"}
    assert building["geometry"][0] == {"lat": 45.002, "lon": 10.002}
    assert building["geometry"][-1] == building["geometry"][0]


def test_relation_members_carry_way_geometry(store):
    elements = {(e["type"], e["id"]): e for e in store.query(
        OSMSource._query_rules(_Box(), ("water",)))}
    lake = elements[("relation", 20)]
    assert [(m["type"], m["ref"], m["role"]) for m in lake["members"]] == [
        ("way", 14, "outer"), ("node", 5, "label")]
    assert len(lake["members"][0]["geometry"]) == 4
    assert "geometry" not in lake["members"][1]


def test_way_found_by_segment_not_by_box(store):
    """Overpass semantics: way 12's box overlaps the patch but no segment
    does; the forest only encloses the patch."""
    found = _ids(store.query(OSMSource._query_rules(_Box(), _FULL)))
    assert ("way", 12) not in found
    assert ("way", 13) not in found
    assert ("way", 11) in found  # crosses the patch with no node inside


def test_rules_filter_values_and_exclusions(store):
    roads = store.query(OSMSource._query_rules(_Box(), ("roads=motorway_link",)))
    assert _ids(roads) == [("way", 15)]
    minor = OSMSource._query_rules(_Box(), ("major_rivers",))
    assert ("way", 16) not in _ids(store.query(minor))
    every = OSMSource._query_rules(_Box(), ("rivers",))
    assert ("way", 16) in _ids(store.query(every))


def test_count_per_family(store):
    counts = store.count(OSMSource._query_rules(_Box(), ("buildings", "structures")))
    assert counts == {"buildings": 2, "structures": 1}


def test_query_rules_need_a_box(store):
    with pytest.raises(ValueError):
        store.query({"buildings": [rule("nwr", "building")]})


@pytest.mark.parametrize("coords", [
    [125_000_000, 455_000_000],                                    # one point
    [125_000_000, 455_000_000, 125_000_100, 455_000_050],          # two points
    [125_000_000, 455_000_000, 125_030_000, 454_990_000, 125_030_001, 454_990_000],
    [125_000_000, 455_000_000, 125_040_000, 455_000_000, -10, -20],  # a long step
])
def test_way_coordinates_round_trip(coords):
    data = np.array(coords, dtype=np.int32)
    blob = _encode(data)
    assert _decode(blob).tolist() == coords
    short_steps = len(coords) > 2 and all(abs(b - a) < 32768 for a, b in zip(coords, coords[2:]))
    assert (len(blob) < data.nbytes) == short_steps  # short steps take 16 bits


def test_identical_tags_are_stored_once(store):
    conn = sqlite3.connect(f"file:{store.path}?mode=ro", uri=True)
    texts = [t for (t,) in conn.execute("SELECT tags FROM tagsets")]
    assert len(texts) == len(set(texts))
    used = conn.execute("SELECT count(DISTINCT tagset), count(*) FROM elements").fetchone()
    assert used[0] < used[1]


def _found(results):
    return sorted((r["name"], r["kind"]) for r in results)


def test_search_finds_places_and_names_by_word_prefixes(store):
    assert _found(store.search("bell")) == [
        ("Città Bella", "city"), ("Lago Bello", "water"), ("Monte Bello", "peak"),
        ("Via Bella", "street")]
    assert _found(store.search("citta be")) == [("Città Bella", "city")]  # accents ignored
    assert _found(store.search("saint")) == [("Sant'Andrea", "village")]  # English name
    assert store.search("  ") == [] and store.search("nowhere") == []


def test_search_merges_the_ways_of_one_street(store):
    [street] = store.search("via bella")
    assert street["bbox"] == pytest.approx([9.995, 44.995, 10.015, 45.005])


def test_search_boxes_relations_by_their_member_ways(store):
    [lake] = store.search("lago")
    assert lake["bbox"] == pytest.approx([9.995, 44.995, 10.015, 45.005])


def test_places_are_not_queried_for_models(store):
    elements = store.query(OSMSource._query_rules(_Box(), _FULL))
    assert ("node", 7) not in _ids(elements) and ("node", 9) not in _ids(elements)
