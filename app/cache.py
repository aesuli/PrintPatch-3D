"""Tiny SQLite-backed TTL cache.

Stands in for the Redis cache from the spec. Keys are stored as a single text
column, values are JSON, and a `expires_at` epoch marks TTL expiry.

Thread safe via per-call connections (SQLite default journal mode is fine for
our low-throughput use case).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


class TTLCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv (
                  key TEXT PRIMARY KEY,
                  value TEXT NOT NULL,
                  expires_at REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_kv_exp ON kv(expires_at)")
        # Entries are otherwise removed only when their own key is read again;
        # keys of older cache versions never are.
        if self.purge_expired():
            self._vacuum()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=MEMORY")
        return conn

    def get(self, key: str):
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT value, expires_at FROM kv WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        value, expires_at = row
        if expires_at < time.time():
            with self._lock, self._conn() as conn:
                conn.execute("DELETE FROM kv WHERE key = ?", (key,))
            return None
        return json.loads(value)

    def put(self, key: str, value, ttl: int) -> None:
        record = json.dumps(value)
        now = time.time()
        with self._lock, self._conn() as conn:
            conn.execute("DELETE FROM kv WHERE expires_at < ?", (now,))
            conn.execute(
                "INSERT OR REPLACE INTO kv(key, value, expires_at) VALUES (?, ?, ?)",
                (key, record, now + ttl),
            )

    def purge_expired(self) -> int:
        """Drop every expired entry; returns how many."""
        with self._lock, self._conn() as conn:
            return conn.execute("DELETE FROM kv WHERE expires_at < ?", (time.time(),)).rowcount

    def _vacuum(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("VACUUM")
            finally:
                conn.close()

    def clear(self) -> int:
        """Drop every entry and give the space back to the disk."""
        with self._lock, self._conn() as conn:
            count = conn.execute("DELETE FROM kv").rowcount
        self._vacuum()
        return count
