"""Saved profiles and patches, kept on the server as one JSON file per kind.

Each kind is a list of entries in the order they were first saved; an entry
has a ``name`` (unique, case ignored) and ``saved_at`` (ms since epoch).
Saving under an existing name replaces that entry in place. Entries are
validated by the caller before they get here.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

KINDS = ("profiles", "patches")


class LibraryError(ValueError):
    pass


class Library:
    def __init__(self, folder: Path):
        self.folder = folder
        self._lock = threading.Lock()

    def _path(self, kind: str) -> Path:
        if kind not in KINDS:
            raise LibraryError(f"Unknown list {kind!r}")
        return self.folder / f"{kind}.json"

    def _read(self, kind: str) -> list[dict[str, Any]]:
        path = self._path(kind)
        try:
            items = json.loads(path.read_text())
        except FileNotFoundError:
            return []
        return [item for item in items if isinstance(item, dict) and item.get("name")]

    def _write(self, kind: str, items: list[dict[str, Any]]) -> None:
        path = self._path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(items, ensure_ascii=False, indent=1))
        os.replace(part, path)

    @staticmethod
    def _index(items: list[dict[str, Any]], name: str) -> int:
        wanted = name.strip().casefold()
        return next((i for i, item in enumerate(items)
                     if item["name"].casefold() == wanted), -1)

    def seed(self, kind: str, entries: list[dict[str, Any]]) -> bool:
        """Writes ``entries`` as the first content of ``kind``.

        Only when the list has never been saved: a user who deletes every
        entry keeps an empty list. Returns whether it wrote.
        """
        with self._lock:
            if self._path(kind).exists():
                return False
            now = int(time.time() * 1000)
            self._write(kind, [{**entry, "saved_at": now + i} for i, entry in enumerate(entries)])
            return True

    def items(self, kind: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._read(kind)

    def save(self, kind: str, entry: dict[str, Any]) -> int:
        """Saves ``entry`` under its name; returns its index."""
        name = str(entry.get("name", "")).strip()
        if not name:
            raise LibraryError("A name is required")
        with self._lock:
            items = self._read(kind)
            stored = {**entry, "name": name, "saved_at": int(time.time() * 1000)}
            index = self._index(items, name)
            if index >= 0:
                items[index] = stored
            else:
                items.append(stored)
                index = len(items) - 1
            self._write(kind, items)
            return index

    def rename(self, kind: str, old: str, new: str) -> int:
        new = new.strip()
        if not new:
            raise LibraryError("A name is required")
        with self._lock:
            items = self._read(kind)
            index = self._index(items, old)
            if index < 0:
                raise LibraryError(f"No saved item named {old!r}")
            other = self._index(items, new)
            if other >= 0 and other != index:
                raise LibraryError(f"An item named {new!r} exists")
            items[index] = {**items[index], "name": new}
            self._write(kind, items)
            return index

    def remove(self, kind: str, name: str) -> None:
        with self._lock:
            items = self._read(kind)
            index = self._index(items, name)
            if index < 0:
                raise LibraryError(f"No saved item named {name!r}")
            del items[index]
            self._write(kind, items)


def default_patches() -> list[dict[str, Any]]:
    """The places a fresh install starts with (``default_patches.json``)."""
    return json.loads((Path(__file__).with_name("default_patches.json")).read_text())
