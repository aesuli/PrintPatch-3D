"""Saved profiles and patches on the server, and the place search API."""
from __future__ import annotations

_PATCH = {"center": {"lon": 9.11, "lat": 39.22}, "width_m": 400.0, "height_m": 300.0,
          "rotation_deg": 15.0, "shape": "circle"}


def _save(client, kind, entry):
    return client.post(f"/library/{kind}/save", json={"entry": entry})


def test_patches_are_saved_in_order_and_replaced_by_name(client):
    assert client.get("/library/patches").json() == {"items": []}
    first = _save(client, "patches", {"name": "Castello", "title": "Cagliari",
                                      "scale_denominator": 5000, "lod": "high",
                                      "patch": _PATCH})
    assert first.status_code == 200 and first.json()["index"] == 0
    _save(client, "patches", {"name": "Poetto", "patch": _PATCH})
    again = _save(client, "patches", {"name": "castello", "patch": {**_PATCH, "width_m": 800}})
    assert again.json()["index"] == 0  # same name, case ignored: replaced in place
    items = client.get("/library/patches").json()["items"]
    assert [item["name"] for item in items] == ["castello", "Poetto"]
    assert items[0]["patch"]["width_m"] == 800 and items[0]["saved_at"] > 0


def test_patches_are_validated(client):
    bad = _save(client, "patches", {"name": "Nowhere", "patch": {**_PATCH, "width_m": -1}})
    assert bad.status_code == 422
    assert _save(client, "patches", {"name": "", "patch": _PATCH}).status_code == 422
    assert client.get("/library/patches").json()["items"] == []


def test_rename_and_delete(client):
    _save(client, "patches", {"name": "A", "patch": _PATCH})
    _save(client, "patches", {"name": "B", "patch": _PATCH})
    taken = client.post("/library/patches/rename", json={"name": "A", "to": "b"})
    assert taken.status_code == 422
    renamed = client.post("/library/patches/rename", json={"name": "A", "to": "C"})
    assert renamed.json()["index"] == 0
    left = client.post("/library/patches/delete", json={"name": "c"}).json()["items"]
    assert [item["name"] for item in left] == ["B"]
    assert client.post("/library/patches/delete", json={"name": "A"}).status_code == 422


def test_profiles_are_validated_and_built_in_names_refused(client):
    default = client.get("/profiles").json()["profiles"][0]["profile"]
    saved = _save(client, "profiles", {**default, "name": "Mine", "saved_at": 1})
    assert saved.status_code == 200
    [item] = client.get("/library/profiles").json()["items"]
    assert item["name"] == "Mine" and item["saved_at"] > 1
    assert item["schema_version"] == default["schema_version"]
    assert _save(client, "profiles", {**default, "name": "Mine", "nonsense": 1}).status_code == 422
    builtin = _save(client, "profiles", {**default, "name": default["name"].upper()})
    assert builtin.status_code == 422
    rename = client.post("/library/profiles/rename", json={"name": "Mine", "to": default["name"]})
    assert rename.status_code == 422


def test_unknown_lists_and_actions(client):
    assert client.get("/library/other").status_code == 422
    assert client.post("/library/patches/copy", json={}).status_code == 404


def test_place_search_without_regions_finds_nothing(client):
    assert client.get("/places", params={"q": "Cagliari"}).json() == {"results": []}
    assert client.get("/places", params={"q": "C"}).json() == {"results": []}


def test_default_patches_are_valid_and_seed_a_new_library_once(tmp_path):
    from app.library import Library, default_patches
    from app.models import SavedPatch

    defaults = default_patches()
    assert len(defaults) >= 8
    assert len({d["name"].casefold() for d in defaults}) == len(defaults)
    for entry in defaults:
        SavedPatch.model_validate(entry)

    library = Library(tmp_path)
    assert library.seed("patches", defaults) is True
    assert [i["name"] for i in library.items("patches")] == [d["name"] for d in defaults]

    for item in library.items("patches"):
        library.remove("patches", item["name"])
    assert library.seed("patches", defaults) is False  # deleting everything is kept
    assert library.items("patches") == []
