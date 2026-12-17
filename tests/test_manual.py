"""The manual (static/manual) stays in step with the app.

The settings reference is generated in the browser from the profile schema
and the dialog's LAYOUT, so these tests check what it cannot: every setting
has help text, every dialog section has notes, and every link into the
manual, and every image it shows, exists.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

from app.render_profiles import RenderProfile

STATIC = Path(__file__).resolve().parent.parent / "static"
MANUAL = STATIC / "manual"


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.notes, self.links, self.images = set(), set(), [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if "data-notes" in attrs:
            self.notes.add(attrs["data-notes"])
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag == "img":
            self.images.append(attrs["src"])


def _page(name: str) -> _Page:
    parser = _Page()
    parser.feed((MANUAL / name).read_text())
    return parser


def _manual_pages() -> list[str]:
    source = (MANUAL / "manual.js").read_text()
    return re.findall(r'\["([\w-]+\.html)", "', source)


def _layout_sections() -> list[str]:
    source = (STATIC / "js" / "settings-layout.js").read_text()
    layout = source[source.index("export const LAYOUT"):]
    return re.findall(r'\{ group: "(?:place|print)", id: "(\w+)"', layout)


def _schema_fields():
    schema = RenderProfile.model_json_schema()
    for section, prop in schema["properties"].items():
        if "$ref" not in prop:
            continue
        definition = schema["$defs"][prop["$ref"].rsplit("/", 1)[-1]]
        for field, meta in definition["properties"].items():
            yield f"{section}.{field}", meta


def test_every_setting_has_help_text():
    # The dialog shows it under the setting and the manual's reference
    # explains the setting with it.
    missing = [path for path, meta in _schema_fields() if not meta.get("description")]
    assert not missing, f"settings without a description in render_profiles.py: {missing}"


def test_every_settings_section_has_notes_in_the_manual():
    sections = _layout_sections()
    assert len(sections) > 10
    notes = _page("settings.html").notes
    assert not set(sections) - notes, "add a <div data-notes=...> to static/manual/settings.html"
    assert not notes - set(sections), "notes for a section LAYOUT no longer has"


def test_manual_pages_exist_and_their_links_and_images_resolve():
    pages = _manual_pages()
    assert pages[0] == "index.html" and len(pages) >= 5
    on_disk = {p.name for p in MANUAL.glob("*.html")}
    assert set(pages) == on_disk, "list each manual page in PAGES in manual.js"
    parsed = {name: _page(name) for name in pages}
    # Anchors the settings reference generates: a section id or a setting.
    generated = set(_layout_sections()) | {
        "set-" + path.replace(".", "-") for path, _meta in _schema_fields()}
    for name, page in parsed.items():
        for src in page.images:
            assert (MANUAL / src).is_file(), f"{name}: missing image {src}"
        for href in page.links:
            if re.match(r"(https?:|/$|/[^m])", href):
                continue
            target, _, anchor = href.partition("#")
            target = target or name
            assert target in parsed, f"{name}: link to unknown page {href}"
            if anchor:
                known = parsed[target].ids | (generated if target == "settings.html" else set())
                assert anchor in known, f"{name}: no #{anchor} in {target}"


def test_app_links_into_the_manual_resolve():
    sources = [STATIC / "index.html", *sorted((STATIC / "js").glob("*.js"))]
    links = [(source.name, href) for source in sources
             for href in re.findall(r'/manual/([\w.-]*(?:#[\w-]+)?)["`]', source.read_text())]
    assert len(links) >= 8
    for source, href in links:
        target, _, anchor = href.partition("#")
        target = target or "index.html"
        assert (MANUAL / target).is_file(), f"{source}: link to missing manual page {href}"
        if anchor:
            assert anchor in _page(target).ids, f"{source}: no #{anchor} in manual/{target}"


def test_the_manual_is_served(client):
    for path in ("/manual/", "/manual/settings.html", "/manual/manual.js", "/js/settings-layout.js"):
        assert client.get(path).status_code == 200, path
