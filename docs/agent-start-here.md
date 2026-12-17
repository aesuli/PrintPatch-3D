# Agent guide

Start here in a new chat. This file has the product context, how to work in
this repository, and the decisions behind the code. Keep it current; history
belongs in the git log.

## Product

PrintPatch 3D turns a rotated map patch into a printable 3D model. The browser
UI (`static/`) draws the patch on a MapLibre map. The FastAPI backend
(`app/main.py`) reads OSM from the regions the user downloaded on the Regions
page (Geofabrik extracts imported into one SQLite store each) and elevations
from their 1° DEM tiles, classifies the features, and builds terrain and
feature solids exported as 3MF, STL or OBJ.

**Backward compatibility is not required** for profiles, API shapes or saved
browser data. Replace old formats
rather than migrating them, and say so in the commit.

## Working rules

- Install `requirements-dev.txt` (the app's requirements plus pytest and
  httpx; the image installs only `requirements.txt`). Run the tests with
  `PYTHONPATH=. python -m pytest -q` (about 40 s). Run the
  narrowest selection while iterating and the whole suite before each commit.
- Dependencies: `requirements.in` and `requirements-dev.in` list the direct
  ones with ranges; the `.txt` files pin every package, resolved for the
  image's Python 3.11 on Linux. To change a version, edit the `.in` file and
  regenerate both locks in the image's Python:
  `docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/w -w /w python:3.11-slim-trixie sh -c 'pip install -q --user pip-tools && for f in requirements requirements-dev; do /tmp/.local/bin/pip-compile -q --strip-extras --no-emit-index-url -o $f.txt $f.in; done'`
  (add `--upgrade` to move everything to the newest allowed versions). Run the
  tests on the new locks and rebuild the image. manifold3d is held below 4:
  4.0 shares fewer vertices between touching parts.
- CI (`.github/workflows/ci.yml`) runs the tests on Python 3.11 with
  osmium-tool installed, and a syntax check of `static/js` (Node 22, each
  file parsed as a module from stdin), on every push.
- Commit each coherent step on `master` with a descriptive message. Keep
  unrelated fixes in their own commits.
- Show the maintainer anything visual (UI, preview, model look) before building
  further on it, and ask when a decision is theirs.
- Units are part of every setting name: `_m` is real-world metres, `_mm` is
  printed millimetres. See "Real-world and print measures" below.
- Semantic decisions (what is included, at what size) go through the scene
  registry (`app/services/scene.py`) and the profile
  (`app/render_profiles.py`), not ad-hoc tag checks in the mesher.
- OSM `layer` is ordering metadata, never a height.
- Every policy that changes output needs bounds, a diagnostic in the export
  stats, and a focused test.
- A geometry error caught and recovered from (`except Exception`) calls
  `geometry_errors.record(stage, exc, feature, outcome=...)`: `DROPPED`
  (the default) when a feature or piece is left out, `FALLBACK` when a
  simpler method runs instead. Never swallow one silently.
- `README.md` is the GitHub landing page; keep contributor detail here.
- The user manual (`static/manual/`, served at `/manual/`) changes with the
  UI. A new or changed setting needs its help text in `render_profiles.py`
  (the dialog and the manual's settings reference both show it); a new
  section in `settings-layout.js` LAYOUT needs its notes in
  `static/manual/settings.html`; a UI change updates the page describing it.
  `tests/test_manual.py` checks help text, section notes, manual anchors
  linked from the app, and images. After a visible UI change, run
  `python tools/manual_screenshots.py` (needs Playwright and a running server
  with the London region; see its docstring) to retake the screenshots.

## Code map

| Area | Start here |
|---|---|
| API, extract and export orchestration | `app/main.py`, `app/models.py` |
| Profile schema, built-in profiles | `app/render_profiles.py` |
| OSM query and normalisation | `app/services/osm.py` (`_query_rules` is the query, as data) |
| Regions: catalogue, downloads, jobs, disk | `app/services/regions.py`, `static/js/regions.js` |
| OSM store (import from PBF, Overpass-shaped queries) | `app/services/osm_store.py` |
| Semantic registry, scene, vertical relations | `app/services/scene.py` |
| Inclusion decisions and summary | `app/services/decision_summary.py`, `feature_decision_report` in `features.py` |
| Model build | `app/services/mesh.py`: `build_full_mesh` runs the stages (`_prepare_scene`, `_count_source_features`, `_profile_transport`, `_add_terrain`, `_add_bridges`, `_add_portals`, `_add_buildings`, `_add_rail_details`, `_add_walls`, `_add_water_structures`, `_record_disabled_families`, `_assemble`) on one shared `_Build` |
| Mesh geometry, lowest layer first | `parts.py` part classes and colours; `features.py` tag classification, widths, heights, decision reports; `solids.py` closed-solid helpers and single-solid validation; `transport.py` road and railway geometry; `water.py` sea, lakes, flat water levels; `surfaces.py` surface zones and their solids and recesses; `terrain.py` terrain parts, DEM conditioning to water, part collisions; `structures.py` walls and water structures; `bridges.py` bridges and elevated roads |
| Model files (STL, 3MF, OBJ) | `app/services/model_files.py` (`export_to_file`) |
| Tunnel and culvert portals | `app/services/portals.py` |
| DEM tiles and geographic helpers | `app/services/dem.py` (`sample_tiles` reads the `.hgt` files; DEM interpolators), `app/services/geo.py` (also lon/lat ↔ metre transforms) |
| Browser UI | `static/index.html`, `static/style.css` (theme tokens), `static/js/` ES modules: `main.js` wiring, `map.js` map/selection/preview, `settings.js` schema-driven dialog, `settings-layout.js` its sections, groups and dependencies (shared with the manual), `viewer.js` 3D viewer (three.js via import map, loaded lazily), `profiles.js` profile and patch stores (server library), `search.js` place search, `help.js` the manual in a panel, `jobs.js` job client, `ui.js` helpers; MapLibre and three.js bundled in `static/vendor/` |
| Saved profiles and patches | `app/library.py` (`/library/{profiles,patches}`), files in `data/printpatch/library/` |
| Jobs and progress | `app/jobs.py`, `app/services/progress.py` |
| Geometry errors recovered from | `app/services/geometry_errors.py`: `record` from any stage; `main._build_model` and the finishing step collect them into `stats["geometry_errors"]` (dropped and fallback counts, per stage, first 20 examples with feature id); the export result card lists them |
| Print finishing (shape, frame, labels, hollow, tiles) | `app/services/finishing.py`, `app/services/strokefont.py` |
| User manual | `static/manual/`: static pages sharing `style.css`; `manual.js` lists the pages and builds the navigation; `settings-ref.js` generates the settings reference from the schema, the Default profile and LAYOUT; screenshots in `img/` from `tools/manual_screenshots.py`; checks in `tests/test_manual.py` |
| Runtime | `compose.yml`, `Dockerfile` (one container; data under `data/printpatch`, tiles in `data/dem`) |
| Tests | `tests/test_<feature>.py` (terrain, surfaces, water, railways, bridges_tunnels, walls, buildings, roofs, landcover, export, finishing, api, …); shared builders in `tests/helpers.py` (`Frame` metric frame, `make_scene`, `part`, `paint`, `read_3mf`, London and flat fixtures), the `client` fixture in `tests/conftest.py` |

## Real-world and print measures

The rule used to place every setting:

- **Measured from the world → metres.** Fallbacks for facts OSM may lack:
  road, lane, waterway and wall widths, floor and building heights, bridge
  clearance and deck thickness, tunnel dimensions, coast distances, sea-level
  offset. Independent of scale. Where one prints thinner than the printability
  minimum, the minimum applies and the export reports it.
- **Invented for legibility → printed millimetres.** Things that exist only in
  the model: road, water and rail recesses, rail-indication width and relief,
  curb reveal, base thickness and edge, assembly gaps, printability minimums,
  labels. A profile in mm looks the same at every scale.
- **Vertical exaggeration** is a unitless print setting.

## Implementation notes

Decisions and pitfalls the code does not show.

### Data

- **Regions only.** OSM and elevations come from the regions downloaded on
  the Regions page (a Geofabrik extract in a local SQLite store, plus the
  1° DEM tiles its polygon touches). Store queries return Overpass
  `out geom`-shaped elements and keep its bbox rule, so the normalisation is
  shared.
- **Store version.** Bump `STORE_VERSION` in `osm_store.py` when the import
  rules or the schema change; older regions then show "Needs rebuilding".
  Without `osmium` on the path the import falls back to pyosmium, about 20×
  slower (fine for tests and small regions).
- **Caches.** Raw store elements and DEM grids are not cached: the local
  reads take a fraction of the semantic stage. OSM and extract cache keys
  carry the regions' fingerprint, so adding or updating a region is never
  served stale.
- **The DEM is partly a surface model** (rooftops, embankments, bridges)
  and contains bathymetry. Hence: the ground under buildings is rebuilt and
  levelled onto pads; river beds take the lowest DEM across and along the
  channel; the sea is a flat surface at `terrain.sea_level_offset_m`.
- **Conditioning order** (`terrain.condition_dem`): sea and lakes, then
  buildings (ground rebuild, breaklines, pads), then the full water pass.
  Building pads planned on the raw DEM sank to the seabed; breaklines read
  before the ground rebuild picked up rooftops.
- **Added DEM points.** River and breakline conditioning append points
  flagged `"added": True` after the grid. Code that needs the grid
  (`_add_patch_corners`, the viewer's bilinear sampler) must skip them.
- **Breaklines move relief, never invent it.** A step is what the slopes
  on each side do not explain; moving the whole DEM drop to the line made
  tall walls out of ordinary hillsides.
- **River levels follow the DEM's bed.** Where embankments are smeared
  into the bed, the fitted level comes out high (metres above the real
  water); this is accepted. Do not carve channels or fit a lower envelope
  unless asked.
- **Metres, not degrees.** Buffer and measure in metres
  (`_geometry_to_metric` / `_geometry_to_lonlat` in `geo.py`); buffering
  in degrees distorts widths with direction and latitude.

### Model

- **Profile to mesher.** The mesher works in world metres;
  `RenderProfile.mesh_settings(mm_per_m)` converts print values into a
  frozen `MeshSettings`. A profile value read by the build must stay out of
  `_FINISHING_ONLY` (export cache key; a test guards it).
- **Detail follows the print scale,** not the patch size (`geo.lod_for_scale`,
  same rule in `main.js`). DEM tiles are 1 arc-second (about 30 m); a finer
  grid only interpolates.
- **Patch size.** Up to 100 km a side, from a town block in full detail to
  mountains as terrain only. Bed size and scale are not limits; long builds
  are warned about from `/estimate`. The estimate's costs were fitted on
  12 measured patches; refit after performance changes.
- **Roads and railways** get one height profile per network
  (`transport_profile.py`), so every way at a shared node gets one height.
- **Below bridges** (`bridges.below`). In the solid modes a fill is sunk
  below the ground by the deck plus the largest recess and overlaps what
  passes below; the assembly's overlap resolution gives the bridge the
  shared volume (no separate cut). That resolution skips mixed-colour
  parts, so bridge meshes are split by colour first.
- **Pinched meshes.** An outline touching itself at a point makes a solid
  using one edge four times; the manifold backend rejects it and the whole
  part is lost. Run `mesh.unpinch` before Booleans on such parts.
- **Shared vertices.** Raised inserts are cut on one lattice anchored on
  the patch, and `flat_fixed` pieces are keyed by DEM rise region and skip
  `merge_vertices`, so neighbouring pieces meet on identical edges.
- **Assembly gap** is off by default (multi-filament printing) and kept as
  a setting.
- **Buildings.** Thin parts are thickened only when they float: thickening
  members that touch others turned merlons and pillars into solid walls.
  Light structures default to `as_mapped`; a canopy gets posts only when it
  touches nothing that reaches the ground. A mapped `height` includes the
  roof; with `building:levels`, the fallback height or a by-type height (not
  `building=roof` canopies or landmarks) the roof sits on top
  (carving it from a guessed height left wide buildings all roof). Roofs are built on the
  full footprint and clipped, so a building cut by the patch edge keeps its
  ridge.
- **Landmarks.** Statues, memorials, artworks, masts, flagpoles and cranes
  are left out (statues are often tagged with the height they stand at).
- **Land cover.** One class per OSM tag value, each assigned to one of the
  user's materials (filament slots are few). The terrain takes the material
  with the largest visible coverage. Land-cover geometry is never
  simplified.

### Output and UI

- **Patch shapes.** Circle and hexagon are the largest centred shape inside
  the width × height box; the same rule is in `map.js`, `viewer.js` and
  `finishing.py`, keep them in step.
- **Filament slots** are written in OrcaSlicer / Bambu Studio format
  (`Metadata/model_settings.config`); PrusaSlicer's is not written. Not yet
  checked by opening an export in those slicers.
  `printer.filament_slots` bounds every assignment: a part or material on a
  slot past it falls back to 0 (slicer default), in the dialog and in the
  profile validator.
- **Resin.** The minimum wall is 0.4 mm (peel forces, not resolution).
  Vents keep a hollow print from sealing into a suction cup on the plate.
- **Exact model in the viewer** (`/models/{key}/mesh.bin`) lives only while
  the mesh cache holds its key.
- **Saved profiles and patches** live only on the server; the browser keeps
  no copy.
- **Settings dialog.** A profile field missing from `LAYOUT`
  (`settings-layout.js`) shows under "More"; add it in the right place.
- **Trying the UI without Docker.** Run `uvicorn app.main:app` with
  `PP_REGIONS_DIR`, `PP_DEM_TILES_DIR`, `PP_CACHE_DIR` and
  `PP_DOWNLOADS_DIR` in a scratch folder and add a small region (Monaco is
  ready in seconds). For synthetic data, monkeypatch
  `OSMSource._query_source` and `DEMSource.sample_grid`. Headless Chromium
  needs `--use-angle=swiftshader --enable-unsafe-swiftshader` for MapLibre.
