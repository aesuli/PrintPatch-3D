"""Take the manual's screenshots (static/manual/img) from the running app.

The UI is served from this working tree, the data from a running
PrintPatch server: requests for a file under static/ are answered from
disk, everything else (the API) goes to the server. So the pictures show
the current UI with real map data, without rebuilding the image.

Needs Playwright, which is not in the requirements:

    pip install playwright && playwright install chromium
    python tools/manual_screenshots.py                  # server on :23543
    python tools/manual_screenshots.py --url http://localhost:8000

The patch must lie in a region that is ready on that server (by default
central London; change it with --centre and --size). It runs a preview and
generates a small 3MF, so it takes a minute or two.
"""
from __future__ import annotations

import argparse
import mimetypes
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
OUT = STATIC / "manual" / "img"
LONG = 10 * 60 * 1000  # ms: a preview or a build on a slow machine


def _serve_static(route):
    path = urlparse(route.request.url).path
    local = STATIC / ("index.html" if path == "/" else path.lstrip("/"))
    if local.is_file() and STATIC in local.resolve().parents:
        kind = mimetypes.guess_type(local.name)[0] or "application/octet-stream"
        if local.suffix == ".js":
            kind = "text/javascript"
        route.fulfill(status=200, body=local.read_bytes(), headers={"Content-Type": kind})
    else:
        route.continue_()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:23543", help="the running PrintPatch server")
    parser.add_argument("--centre", default="51.51010, -0.13420", help="patch centre, 'lat, lon'")
    parser.add_argument("--size", default="420x300", help="patch width x height in metres")
    parser.add_argument("--scale", default="2500", help="scale denominator")
    parser.add_argument("--theme", default="light", choices=["light", "dark"])
    args = parser.parse_args()
    width, height = args.size.lower().split("x")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Needs Playwright: pip install playwright && playwright install chromium", file=sys.stderr)
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    shot = lambda locator, name: (locator.screenshot(path=str(OUT / name)), print("wrote", OUT / name))  # noqa: E731

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True,
                                      color_scheme=args.theme)
        context.add_init_script(f"localStorage.setItem('pp-theme', '{args.theme}');")
        context.route("**/*", _serve_static)
        page = context.new_page()
        page.goto(args.url)
        page.wait_for_selector("#profile-select option", state="attached")
        if page.locator("#regions-page").is_visible():
            page.click("#nav-map")

        # The patch: centre, size, scale.
        page.fill("#centre-input", args.centre)
        page.press("#centre-input", "Enter")
        for selector, value in (("#width-m-input", width), ("#height-m-input", height)):
            page.fill(selector, value)
            page.press(selector, "Enter")
        page.fill("#scale-denominator", args.scale)
        page.press("#scale-denominator", "Enter")
        page.fill("#title-input", "Piccadilly")
        page.wait_for_timeout(1500)  # map tiles

        # Preview, then the summary opened.
        page.click("#btn-preview")
        page.wait_for_selector("#preview-result:not([hidden])", timeout=LONG)
        page.click(".maplibregl-ctrl-zoom-out")  # the patch with room around it
        page.wait_for_timeout(2500)
        shot(page.locator(".map-wrap"), "map-patch.png")
        page.evaluate("document.getElementById('panel-scroll').scrollTop = 0")
        shot(page, "overview.png")
        # Taller, so the opened summary is not under the export footer.
        page.set_viewport_size({"width": 1440, "height": 1500})
        page.click("#summary-toggle")
        page.locator("#sec-preview").scroll_into_view_if_needed()
        shot(page.locator("#sec-preview"), "preview.png")
        page.click("#summary-toggle")
        page.set_viewport_size({"width": 1440, "height": 900})

        # The approximate 3D model.
        page.click('#view-seg [data-view="3d"]')
        page.wait_for_timeout(3000)
        shot(page.locator(".map-wrap"), "viewer.png")
        page.click('#view-seg [data-view="map"]')

        # The settings dialog on Buildings.
        page.click("#btn-settings")
        page.click('#settings-nav [data-section="buildings"]')
        page.wait_for_timeout(300)
        shot(page.locator("#settings-dialog"), "settings.png")
        page.click("#settings-done")

        # Generating, then the result.
        page.click('#format-seg [data-format="3mf"]')
        with page.expect_download(timeout=LONG):
            page.click("#btn-generate")
            page.wait_for_selector("#progress-stages li.done", timeout=LONG)
            page.wait_for_timeout(500)
            shot(page.locator("#panel"), "progress.png")
        page.wait_for_selector("#sec-export-result:not([hidden])", timeout=LONG)
        page.wait_for_timeout(500)
        shot(page.locator("#panel"), "result.png")

        # The Regions page.
        page.click("#nav-regions")
        page.wait_for_timeout(2500)
        shot(page, "regions.png")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
