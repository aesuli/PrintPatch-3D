"""A local OSM store built from a Geofabrik extract, queried like Overpass.

``import_pbf`` keeps the objects that match the query rules (and the ways
their relations reference) and writes one SQLite file with an R-tree per
family. ``OSMStore.query`` returns elements shaped as Overpass ``out geom``
returns them, so the normaliser in ``osm.py`` reads them unchanged.

Bounding-box semantics follow Overpass: a node matches when it lies in the
box, a way when one of its segments touches the box, a relation when one of
its member ways does. A way that only encloses the box is not found.
"""
from __future__ import annotations

import itertools
import re
from array import array
from itertools import accumulate
import json
import logging
import shutil
import subprocess
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Bump when the schema or the way an extract is filtered changes: regions
# built with another version must be processed again.
STORE_VERSION = 3

_TYPE_CODE = {"node": 0, "way": 1, "relation": 2}
_TYPE_NAME = ("node", "way", "relation")
_SCALE = 1e7  # OSM fixed-point coordinates: 1e-7 degree


@dataclass(frozen=True)
class Rule:
    """One Overpass-style filter: ``types[key]``, ``[key=v]``, ``[key~"^(a|b)$"]``.

    ``exclude`` drops those values (``[key][key!~"^(a|b)$"]``). ``bbox`` is
    (west, south, east, north); None only in import rules.
    """
    types: frozenset[str]
    key: str
    values: frozenset[str] | None = None
    exclude: frozenset[str] | None = None
    bbox: tuple[float, float, float, float] | None = None

    def matches(self, tags: dict[str, str]) -> bool:
        value = tags.get(self.key)
        if value is None:
            return False
        if self.values is not None and value not in self.values:
            return False
        if self.exclude is not None and value in self.exclude:
            return False
        return True


def rule(types: str, key: str, values: Iterable[str] | None = None,
         exclude: Iterable[str] | None = None,
         bbox: tuple[float, float, float, float] | None = None) -> Rule:
    """``types`` as Overpass spells it: ``nwr``, ``wr``, ``way``, ``relation``…"""
    names = {"nwr": ("node", "way", "relation"), "wr": ("way", "relation"),
             "node": ("node",), "way": ("way",), "relation": ("relation",)}[types]
    return Rule(frozenset(names), key,
                None if values is None else frozenset(values),
                None if exclude is None else frozenset(exclude), bbox)


class ImportCancelled(Exception):
    pass


# ── Place search ─────────────────────────────────────────────────────
# Named objects are indexed at import in two full-text tables: ``places``
# (settlements, islands, peaks: few, ranked) and ``names`` (streets, water,
# buildings, areas: many). Kind and rank (lower first) come from the tags.
_PLACE_RANKS = {"city": 0, "town": 1, "village": 2, "island": 2, "suburb": 3,
                "hamlet": 4, "quarter": 4, "neighbourhood": 4, "islet": 5,
                "locality": 5}
_PLACE_TABLE_MAX_RANK = 5


def name_kind(tags: dict[str, str]) -> tuple[str, int]:
    """What a named object is, for the search results, and its rank."""
    place = tags.get("place")
    if place in _PLACE_RANKS:
        return place, _PLACE_RANKS[place]
    if tags.get("natural") in ("peak", "volcano"):
        return tags["natural"], 4
    if "highway" in tags:
        return "street", 7
    if "waterway" in tags or tags.get("natural") == "water" or "water" in tags:
        return "water", 6
    if any(key in tags for key in ("railway", "public_transport")):
        return "railway", 7
    if any(key in tags for key in ("building", "building:part", "man_made", "amenity")):
        return "building", 6
    return "area", 6


def _name_row(tags: dict[str, str], box: tuple[float, float, float, float]) -> tuple | None:
    name = tags.get("name", "").strip()
    if not name:
        return None
    english = tags.get("name:en", "").strip()
    kind, rank = name_kind(tags)
    return (name, english if english and english != name else None, kind, rank, *box)


def _build_name_index(conn: sqlite3.Connection) -> None:
    """Merge the raw name rows (one street is many ways) per name, kind and
    0.02° cell, then index them for prefix search."""
    for table, ranks in (("places", f"rank <= {_PLACE_TABLE_MAX_RANK}"),
                         ("names", f"rank > {_PLACE_TABLE_MAX_RANK}")):
        conn.executescript(f"""
            CREATE TABLE {table} (rowid INTEGER PRIMARY KEY, name TEXT, name_en TEXT,
                                  kind TEXT, rank INTEGER, west REAL, south REAL,
                                  east REAL, north REAL);
            INSERT INTO {table} (name, name_en, kind, rank, west, south, east, north)
                SELECT name, max(name_en), kind, min(rank), min(west), min(south),
                       max(east), max(north)
                FROM names_raw WHERE {ranks}
                GROUP BY name, kind, CAST((west + east) * 25 AS INTEGER),
                         CAST((south + north) * 25 AS INTEGER);
            CREATE VIRTUAL TABLE {table}_fts USING fts5(
                name, name_en, content='{table}', content_rowid='rowid',
                tokenize='unicode61 remove_diacritics 2');
            INSERT INTO {table}_fts ({table}_fts) VALUES ('rebuild');
        """)
    conn.execute("DROP TABLE names_raw")


def _merge_nearby(items: list[dict[str, Any]], gap: float = 0.015) -> list[dict[str, Any]]:
    """One result per name and kind for boxes less than ``gap`` degrees
    apart (the import merges per cell; a street can cross cells)."""
    merged: list[dict[str, Any]] = []
    for item in items:
        box = list(item["bbox"])
        for other in merged:
            if other["name"] != item["name"] or other["kind"] != item["kind"]:
                continue
            ob = other["bbox"]
            if (box[0] - gap <= ob[2] and ob[0] <= box[2] + gap
                    and box[1] - gap <= ob[3] and ob[1] <= box[3] + gap):
                other["bbox"] = [min(ob[0], box[0]), min(ob[1], box[1]),
                                 max(ob[2], box[2]), max(ob[3], box[3])]
                other["rank"] = min(other["rank"], item["rank"])
                other["name_en"] = other["name_en"] or item["name_en"]
                break
        else:
            merged.append({**item, "bbox": box})
    return merged


def _fts_query(text: str) -> str | None:
    """Every word of ``text`` as a prefix, all required."""
    words = re.findall(r"\w+", text)
    return " ".join(f'"{word}"*' for word in words) if words else None


class _Matcher:
    """Which families an object belongs to, looked up by its tag keys."""

    def __init__(self, rules_by_family: dict[str, list[Rule]]):
        self.families = sorted(rules_by_family)
        self.by_key: dict[str, list[tuple[str, Rule]]] = {}
        for family, rules in rules_by_family.items():
            for r in rules:
                self.by_key.setdefault(r.key, []).append((family, r))
        self.keys = sorted(self.by_key)

    def match(self, type_name: str, tags: dict[str, str]) -> list[str]:
        found: list[str] = []
        for key in tags:
            for family, r in self.by_key.get(key, ()):
                if family not in found and type_name in r.types and r.matches(tags):
                    found.append(family)
        return found


def _schema(conn: sqlite3.Connection, families: list[str]) -> None:
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE tagsets (id INTEGER PRIMARY KEY, tags TEXT);
        CREATE TABLE elements (rowid INTEGER PRIMARY KEY, type INTEGER, id INTEGER,
                               tagset INTEGER, data BLOB);
        CREATE TABLE ways (id INTEGER PRIMARY KEY, data BLOB);
        CREATE TABLE relation_ways (element INTEGER, way INTEGER);
        CREATE TABLE names_raw (name TEXT, name_en TEXT, kind TEXT, rank INTEGER,
                                west REAL, south REAL, east REAL, north REAL);
        """
    )
    for family in families:
        conn.execute(f"CREATE VIRTUAL TABLE rtree_{family} USING rtree"
                     "(rowid, minx, maxx, miny, maxy)")


def import_pbf(
    pbf: Path,
    out: Path,
    rules_by_family: dict[str, list[Rule]],
    work_dir: Path,
    on_step: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Build ``out`` from the extract ``pbf``; returns counts and timings.

    Steps: ``filter`` (matching objects plus the objects they reference
    into a smaller PBF), ``import`` (geometry into SQLite), ``index``
    (relation boxes). ``out`` is written under another name and renamed when
    complete, so a failed or cancelled import leaves the previous one.
    """
    import osmium

    matcher = _Matcher(rules_by_family)
    work_dir.mkdir(parents=True, exist_ok=True)
    filtered = work_dir / "filtered.osm.pbf"
    partial = out.with_name(out.name + ".part")
    partial.unlink(missing_ok=True)
    timings: dict[str, float] = {}

    def check() -> None:
        if cancelled is not None and cancelled():
            raise ImportCancelled()

    # 1 · filter: what a rule matches and what it references.
    if on_step:
        on_step("filter")
    start = time.monotonic()
    check()
    _filter(pbf, filtered, rules_by_family, matcher, check)
    timings["filter_s"] = time.monotonic() - start
    check()

    # 2 · import
    if on_step:
        on_step("import")
    start = time.monotonic()
    conn = sqlite3.connect(partial)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-131072")  # 128 MB: R-tree inserts revisit nodes
    _schema(conn, matcher.families)
    wkb = osmium.geom.WKBFactory()
    all_nodes = osmium.geom.use_nodes.ALL
    elements: list[tuple] = []
    ways: list[tuple] = []
    tagsets: list[tuple] = []
    # Most objects share their tags with many others ({"building": "yes"}):
    # each distinct set is stored once. The lookup is bounded; past it a
    # repeated set is stored again, which costs space but stays correct.
    tagset_ids: dict[tuple, int] = {}

    def tagset(tags: dict[str, str]) -> int:
        key = tuple(tags.items())
        found = tagset_ids.get(key)
        if found is None:
            found = len(tagsets) + tagset.count + 1
            tagsets.append((found, json.dumps(tags, separators=(",", ":"))))
            if len(tagset_ids) < _TAGSET_CACHE:
                tagset_ids[key] = found
        return found
    tagset.count = 0  # type: ignore[attr-defined]

    rtree_rows: dict[str, list[tuple]] = {f: [] for f in matcher.families}
    relation_ways: list[tuple] = []
    relation_families: dict[int, list[str]] = {}
    name_rows: list[tuple] = []
    relation_tags: dict[int, dict[str, str]] = {}  # named relations, boxed at index
    rowid = 0
    counts = {"nodes": 0, "ways": 0, "relations": 0, "member_ways": 0}

    def flush() -> None:
        conn.executemany("INSERT INTO tagsets VALUES (?,?)", tagsets)
        tagset.count += len(tagsets)  # type: ignore[attr-defined]
        tagsets.clear()
        conn.executemany("INSERT INTO elements VALUES (?,?,?,?,?)", elements)
        conn.executemany("INSERT INTO ways VALUES (?,?)", ways)
        conn.executemany("INSERT INTO relation_ways VALUES (?,?)", relation_ways)
        conn.executemany("INSERT INTO names_raw VALUES (?,?,?,?,?,?,?,?)", name_rows)
        name_rows.clear()
        for family, rows in rtree_rows.items():
            conn.executemany(f"INSERT INTO rtree_{family} VALUES (?,?,?,?,?)", rows)
            rows.clear()
        elements.clear()
        ways.clear()
        relation_ways.clear()
        check()

    # Tagged nodes first; then ways and relations, with the node locations
    # (recorded before the filter, so untagged nodes never reach Python).
    nodes = osmium.FileProcessor(str(filtered), osmium.osm.NODE).with_filter(
        osmium.filter.EmptyTagFilter())
    rest = osmium.FileProcessor(str(filtered)).with_locations("flex_mem").with_filter(
        osmium.filter.EntityFilter(osmium.osm.WAY | osmium.osm.RELATION))
    for obj in itertools.chain(nodes, rest):
        kind = obj.type_str()
        if kind == "n":
            if not obj.location.valid():
                continue
            tags = _tags(obj)
            families = matcher.match("node", tags)
            if not families:
                continue
            rowid += 1
            x, y = obj.location.x, obj.location.y
            elements.append((rowid, 0, obj.id, tagset(tags),
                             np.array([x, y], dtype=np.int32).tobytes()))
            lon, lat = x / _SCALE, y / _SCALE
            for family in families:
                rtree_rows[family].append((rowid, lon, lon, lat, lat))
            if "name" in tags and (row := _name_row(tags, (lon, lat, lon, lat))):
                name_rows.append(row)
            counts["nodes"] += 1
        elif kind == "w":
            coords = _way_coords(obj, wkb, all_nodes)
            if coords is None:
                continue
            lons, lats = coords[0::2], coords[1::2]
            box = (int(lons.min()) / _SCALE, int(lats.min()) / _SCALE,
                   int(lons.max()) / _SCALE, int(lats.max()) / _SCALE)
            ways.append((obj.id, _encode(coords)))
            tags = _tags(obj)
            families = matcher.match("way", tags) if tags else []
            if families:
                rowid += 1
                elements.append((rowid, 1, obj.id, tagset(tags), None))
                for family in families:
                    rtree_rows[family].append((rowid, box[0], box[2], box[1], box[3]))
                if "name" in tags and (row := _name_row(tags, box)):
                    name_rows.append(row)
                counts["ways"] += 1
            else:
                counts["member_ways"] += 1
        else:
            tags = _tags(obj)
            families = matcher.match("relation", tags)
            if not families:
                continue
            rowid += 1
            members = [[m.type, m.ref, m.role] for m in obj.members]
            elements.append((rowid, 2, obj.id, tagset(tags),
                             json.dumps(members, separators=(",", ":"))))
            # The box comes from the member ways, once they are all in.
            relation_ways.extend((rowid, m[1]) for m in members if m[0] == "w")
            relation_families[rowid] = families
            if "name" in tags:
                relation_tags[rowid] = tags
            counts["relations"] += 1
        if len(elements) + len(ways) + len(tagsets) >= 50_000:
            flush()
    flush()
    timings["import_s"] = time.monotonic() - start

    # 3 · index: relation boxes from their member ways
    if on_step:
        on_step("index")
    start = time.monotonic()
    conn.execute("CREATE INDEX relation_ways_element ON relation_ways (element)")
    boxes: dict[int, list[int]] = {}
    for element, blob in conn.execute(
            "SELECT r.element, w.data FROM relation_ways r JOIN ways w ON w.id = r.way"):
        xy = _decode(blob)
        lons, lats = xy[0::2], xy[1::2]
        box = [int(lons.min()), int(lats.min()), int(lons.max()), int(lats.max())]
        known = boxes.get(element)
        if known is None:
            boxes[element] = box
        else:
            known[:] = [min(known[0], box[0]), min(known[1], box[1]),
                        max(known[2], box[2]), max(known[3], box[3])]
    for element, (minx, miny, maxx, maxy) in boxes.items():
        for family in relation_families.get(element, ()):
            rtree_rows[family].append((element, minx / _SCALE, maxx / _SCALE,
                                       miny / _SCALE, maxy / _SCALE))
        tags = relation_tags.get(element)
        if tags and (row := _name_row(tags, (minx / _SCALE, miny / _SCALE,
                                             maxx / _SCALE, maxy / _SCALE))):
            name_rows.append(row)
    flush()
    _build_name_index(conn)
    conn.execute("DROP TABLE relation_ways")
    conn.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("version", str(STORE_VERSION)),
        ("families", ",".join(matcher.families)),
        ("built_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    ])
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    timings["index_s"] = time.monotonic() - start
    partial.replace(out)
    filtered.unlink(missing_ok=True)
    return {**counts, **timings}


def tags_filter_expressions(rules_by_family: dict[str, list[Rule]]) -> list[str]:
    """The rules as ``osmium tags-filter`` expressions (exclusions widen to
    the key: the import applies the exact rule)."""
    out = []
    for rules in rules_by_family.values():
        for r in rules:
            types = "".join(t[0] for t in ("node", "way", "relation") if t in r.types)
            values = "=" + ",".join(sorted(r.values)) if r.values else ""
            expression = f"{types}/{r.key}{values}"
            if expression not in out:
                out.append(expression)
    return out


def _filter(pbf: Path, filtered: Path, rules_by_family: dict[str, list[Rule]],
            matcher: _Matcher, check: Callable[[], None]) -> None:
    """``osmium tags-filter`` (C++, about a minute for Italy) when installed;
    otherwise pyosmium, which handles each object in Python (half an hour
    and more for a country: fine for tests and small extracts)."""
    import osmium

    tool = shutil.which("osmium")
    if tool:
        expressions = filtered.with_suffix(".txt")
        expressions.write_text("\n".join(tags_filter_expressions(rules_by_family)) + "\n")
        process = subprocess.Popen(
            [tool, "tags-filter", str(pbf), "-e", str(expressions), "-o", str(filtered),
             "--overwrite", "--no-progress"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    check()
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            expressions.unlink(missing_ok=True)
        if process.returncode != 0:
            raise RuntimeError(f"osmium tags-filter failed: {process.stderr.read()[-300:]}")
        return
    count = 0
    with osmium.BackReferenceWriter(str(filtered), ref_src=str(pbf),
                                    overwrite=True, remove_tags=True) as writer:
        for obj in osmium.FileProcessor(str(pbf)).with_filter(
                osmium.filter.KeyFilter(*matcher.keys)):
            count += 1
            if count % 200_000 == 0:
                check()
            tags = {t.k: t.v for t in obj.tags}
            if matcher.match(_TYPE_NAME["nwr".index(obj.type_str())], tags):
                writer.add(obj)


def _way_coords(obj: Any, wkb: Any, all_nodes: Any) -> np.ndarray | None:
    """Fixed-point lon, lat pairs of a way's located nodes, in order."""
    try:
        raw = bytes.fromhex(wkb.create_linestring(obj, use_nodes=all_nodes))
        values = np.frombuffer(raw, dtype="<f8", offset=9)
        return np.rint(values * _SCALE).astype(np.int32)
    except Exception:
        located = [(n.x, n.y) for n in obj.nodes if n.location.valid()]
        if not located:
            return None
        return np.array(located, dtype=np.int32).reshape(-1)


_TAGSET_CACHE = 250_000


def _tags(obj: Any) -> dict[str, str]:
    """An object's tags as a dict. Through pyosmium's C++ accessors when it
    has them: about three times faster than iterating ``obj.tags``."""
    try:
        data = obj._pyosmium_data
        it = data.tags_begin()
        nxt = data.tags_next
        return dict([nxt(it) for _ in range(data.tags_size())])
    except AttributeError:
        return {t.k: t.v for t in obj.tags}


def _encode(coords: np.ndarray) -> bytes:
    """A way's int32 lon, lat pairs, as steps from the first point in int16
    when every step fits (most ways: steps under about 360 m), else as is."""
    if len(coords) > 2:
        steps = np.diff(coords.reshape(-1, 2), axis=0)
        if int(np.abs(steps).max()) <= 32767:
            return b"\x01" + coords[:2].tobytes() + steps.astype(np.int16).tobytes()
    return b"\x00" + coords.tobytes()


def _decode(blob: bytes) -> np.ndarray:
    """Inverse of ``_encode``: the flat int32 lon, lat pairs."""
    if blob[0] == 0:
        return np.frombuffer(blob, dtype=np.int32, offset=1)
    first = np.frombuffer(blob, dtype=np.int32, count=2, offset=1)
    steps = np.frombuffer(blob, dtype=np.int16, offset=9).astype(np.int32).reshape(-1, 2)
    return np.concatenate([first, (first + np.cumsum(steps, axis=0)).reshape(-1)])


def _geometry(blob: bytes) -> list[dict[str, float]]:
    # Plain Python: most ways have a few points, where numpy's per-call
    # overhead costs more than the arithmetic.
    if blob[0] == 0:
        values = array("i", blob[1:])
        xs, ys = values[0::2], values[1::2]
    else:
        first = array("i", blob[1:9])
        steps = array("h", blob[9:])
        xs = accumulate(steps[0::2], initial=first[0])
        ys = accumulate(steps[1::2], initial=first[1])
    return [{"lat": y / _SCALE, "lon": x / _SCALE} for x, y in zip(xs, ys)]


def _touches(blob: bytes, bbox: tuple[float, float, float, float]) -> bool:
    """A segment of the way touches the box (Overpass's way-in-bbox test)."""
    import shapely

    values = (_decode(blob) / _SCALE).reshape(-1, 2)
    box = shapely.box(*bbox)
    if len(values) == 1:
        return bool(shapely.intersects(box, shapely.points(values[0])))
    return bool(shapely.intersects(box, shapely.linestrings(values)))


class OSMStore:
    """Read side of one region's store. Safe to share between threads."""

    def __init__(self, path: Path):
        self.path = path
        self._local = threading.local()
        meta = dict(self._conn().execute("SELECT key, value FROM meta"))
        self.version = int(meta.get("version", 0))
        self.families = set(filter(None, meta.get("families", "").split(",")))

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True,
                                   check_same_thread=False)
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def search(self, text: str, limit: int = 50) -> list[dict[str, Any]]:
        """Named objects whose names start with every word of ``text``:
        all matching places (few), and the first ``limit`` other names."""
        query = _fts_query(text)
        if query is None:
            return []
        out = []
        for table, cap in (("places", 1000), ("names", limit)):
            rows = self._conn().execute(
                f"SELECT p.name, p.name_en, p.kind, p.rank, p.west, p.south, p.east, p.north "
                f"FROM {table}_fts JOIN {table} p ON p.rowid = {table}_fts.rowid "
                f"WHERE {table}_fts MATCH ? LIMIT ?", (query, cap))
            out.extend({"name": name, "name_en": english, "kind": kind, "rank": rank,
                        "bbox": [west, south, east, north]}
                       for name, english, kind, rank, west, south, east, north in rows)
        return _merge_nearby(out)

    def _candidates(self, family: str, bbox: tuple[float, float, float, float]):
        w, s, e, n = bbox
        return self._conn().execute(
            f"SELECT el.rowid, el.type, el.id, el.tagset, el.data, "
            f"r.minx, r.miny, r.maxx, r.maxy FROM rtree_{family} r "
            f"JOIN elements el ON el.rowid = r.rowid "
            f"WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ?",
            (e, w, n, s),
        )

    def _tagsets(self) -> Callable[[int], dict[str, str]]:
        """A lookup of tag sets by id that parses each one once."""
        conn = self._conn()
        parsed: dict[int, dict[str, str]] = {}

        def get(tagset_id: int) -> dict[str, str]:
            tags = parsed.get(tagset_id)
            if tags is None:
                text = conn.execute("SELECT tags FROM tagsets WHERE id = ?",
                                    (tagset_id,)).fetchone()[0]
                tags = parsed[tagset_id] = json.loads(text)
            return tags
        return get

    def count(self, rules_by_family: dict[str, list[Rule]]) -> dict[str, int]:
        """Elements per family whose box meets the query box (an estimate:
        no segment test)."""
        out: dict[str, int] = {}
        tagsets = self._tagsets()
        for family, rules in rules_by_family.items():
            if family not in self.families:
                continue
            seen: set[int] = set()
            for bbox, group in _by_bbox(rules).items():
                for rowid, type_code, _id, tags, *_ in self._candidates(family, bbox):
                    if rowid in seen:
                        continue
                    t = tagsets(tags)
                    name = _TYPE_NAME[type_code]
                    if any(name in r.types and r.matches(t) for r in group):
                        seen.add(rowid)
            out[family] = len(seen)
        return out

    def query(self, rules_by_family: dict[str, list[Rule]]) -> list[dict[str, Any]]:
        """Overpass ``out geom`` elements matching any rule, sorted as
        Overpass sorts them (nodes, ways, relations, each by id)."""
        conn = self._conn()
        found: dict[int, dict[str, Any]] = {}
        tagsets = self._tagsets()
        for family, rules in rules_by_family.items():
            if family not in self.families:
                continue
            for bbox, group in _by_bbox(rules).items():
                w, s, e, n = bbox
                for (rowid, type_code, osm_id, tags, data,
                     minx, miny, maxx, maxy) in self._candidates(family, bbox):
                    if rowid in found:
                        continue
                    t = tagsets(tags)
                    name = _TYPE_NAME[type_code]
                    if not any(name in r.types and r.matches(t) for r in group):
                        continue
                    inside = minx >= w and maxx <= e and miny >= s and maxy <= n
                    element = self._element(conn, type_code, osm_id, t, data,
                                            None if inside else bbox)
                    if element is not None:
                        found[rowid] = element
        return sorted(found.values(),
                      key=lambda el: (_TYPE_CODE[el["type"]], el["id"]))

    def _element(self, conn, type_code, osm_id, tags, data, edge_bbox):
        """The element, or None when ``edge_bbox`` is given and no segment
        of it touches that box."""
        if type_code == 0:
            lon, lat = (np.frombuffer(data, dtype=np.int32) / _SCALE).tolist()
            if edge_bbox is not None:
                w, s, e, n = edge_bbox
                if not (w <= lon <= e and s <= lat <= n):
                    return None
            return {"type": "node", "id": osm_id, "lat": lat, "lon": lon, "tags": dict(tags)}
        if type_code == 1:
            row = conn.execute("SELECT data FROM ways WHERE id = ?", (osm_id,)).fetchone()
            if row is None or (edge_bbox is not None and not _touches(row[0], edge_bbox)):
                return None
            return {"type": "way", "id": osm_id, "tags": dict(tags),
                    "geometry": _geometry(row[0])}
        members_in = json.loads(data)
        way_ids = [ref for kind, ref, _role in members_in if kind == "w"]
        blobs: dict[int, bytes] = {}
        for start in range(0, len(way_ids), 500):
            chunk = way_ids[start:start + 500]
            blobs.update(conn.execute(
                f"SELECT id, data FROM ways WHERE id IN ({','.join('?' * len(chunk))})",
                chunk))
        if edge_bbox is not None and not any(
                _touches(blob, edge_bbox) for blob in blobs.values()):
            return None
        members = []
        for kind, ref, role in members_in:
            member: dict[str, Any] = {"type": {"n": "node", "w": "way", "r": "relation"}[kind],
                                      "ref": ref, "role": role}
            if kind == "w" and ref in blobs:
                member["geometry"] = _geometry(blobs[ref])
            members.append(member)
        return {"type": "relation", "id": osm_id, "tags": dict(tags), "members": members}


def _by_bbox(rules: list[Rule]) -> dict[tuple[float, float, float, float], list[Rule]]:
    groups: dict[tuple[float, float, float, float], list[Rule]] = {}
    for r in rules:
        if r.bbox is None:
            raise ValueError("query rules need a bbox")
        groups.setdefault(r.bbox, []).append(r)
    return groups
