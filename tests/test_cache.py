"""TTLCache basic semantics."""
import time

from app.cache import TTLCache


def test_put_get(tmp_path):
    c = TTLCache(tmp_path / "a.sqlite")
    c.put("k", {"x": 1}, ttl=60)
    assert c.get("k") == {"x": 1}


def test_expiry(tmp_path):
    c = TTLCache(tmp_path / "a.sqlite")
    c.put("k", "v", ttl=1)
    time.sleep(1.2)
    assert c.get("k") is None


def test_clear(tmp_path):
    c = TTLCache(tmp_path / "a.sqlite")
    c.put("a", 1, 60)
    c.put("b", 2, 60)
    assert c.clear() == 2
    assert c.get("a") is None


def _keys(cache):
    import sqlite3
    with sqlite3.connect(cache.path) as conn:
        return {row[0] for row in conn.execute("SELECT key FROM kv")}


def test_expired_entries_of_other_keys_go_on_put(tmp_path):
    c = TTLCache(tmp_path / "a.sqlite")
    c.put("old", 1, ttl=-1)
    c.put("live", 2, ttl=60)
    assert _keys(c) == {"live"}


def test_expired_entries_go_when_the_cache_opens(tmp_path):
    c = TTLCache(tmp_path / "a.sqlite")
    c.put("live", 2, ttl=60)
    import sqlite3
    with sqlite3.connect(c.path) as conn:  # an entry of an older cache version
        conn.execute("INSERT INTO kv VALUES ('v1:old', '1', ?)", (time.time() - 1,))
    reopened = TTLCache(tmp_path / "a.sqlite")
    assert _keys(reopened) == {"live"}
    assert reopened.get("live") == 2
