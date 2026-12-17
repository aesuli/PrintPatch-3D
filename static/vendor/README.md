Third-party libraries served by the app, so it needs the network only for
the base map tiles. Unmodified release files (MapLibre's source-map comment
removed), each with its licence:

- `maplibre-gl-4.7.1/`: MapLibre GL JS 4.7.1, `dist/maplibre-gl.js` and
  `dist/maplibre-gl.css` (BSD-3-Clause).
- `three-0.160.0/`: three.js r160, `build/three.module.js` and
  `examples/jsm/controls/OrbitControls.js` (MIT). The import map in
  `index.html` maps `three` and `three/addons/` here.

To upgrade, replace the files from unpkg.com/<package>@<version>/ and the
paths in `index.html`.
