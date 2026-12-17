# PrintPatch 3D

**Turn a place on the map into a model you can print.**

PrintPatch 3D lets you select and rotate a rectangular map patch, choose how its
terrain and mapped features should look, and export a printable 3D model.
Choose a neighborhood, coastline, railway, or landscape and create a physical
keepsake from it.

![Selecting a patch on the map](static/manual/img/overview.png)

<table>
  <tr>
    <td><img src="static/manual/img/viewer.png" alt="The patch in the 3D viewer"></td>
    <td><img src="static/manual/img/settings.png" alt="The model settings dialog"></td>
  </tr>
  <tr>
    <td align="center">The model in the 3D viewer</td>
    <td align="center">Model settings, with every value in real-world or printed units</td>
  </tr>
</table>

## What you can do

- Select, resize, and rotate a map patch; control its printed scale.
- Include terrain, buildings, roads, railways, water, and selected structures.
- Adjust rendering settings and save or share them as profile files.
- Export as **3MF**, **STL**, or **OBJ**.
- Download the regions you need (OpenStreetMap and elevation) and remove
  them when you are done; everything then runs on your computer.

The app includes a user manual: the **Manual** button in its top bar, or
`/manual/` on the running server.

Models are derived from mapped and elevation data. Some dimensions and details
are inferred or simplified to make the result printable; they are not survey
products.

## Running

You need Docker with the Compose plugin and an internet connection.

```bash
git clone https://github.com/aesuli/PrintPatch-3D.git
cd PrintPatch-3D
cp .env.example .env
docker compose up -d --build
```

Open [http://localhost:23543](http://localhost:23543). The first time, the
**Regions** page asks you to choose a region: a country or a smaller area from
the [Geofabrik](https://download.geofabrik.de/) catalogue. PrintPatch
downloads its OpenStreetMap extract and elevation tiles, prepares them, and
shows the progress, the disk space each region takes and how long it should
take. Terrain-only patches work as soon as the elevation tiles are in; roads,
buildings and water follow when processing ends.

Add more regions, update them when Geofabrik publishes newer data, and remove
the ones you no longer need from the same page. A region needs a few times its
extract size on disk while it is processed (Italy: about 2 GB to download).

The web port can be changed with `PRINTPATCH_PORT` in `.env`. Regions and other
data are kept under `data/` between restarts; a download interrupted by a
restart continues where it stopped. Stop the application with
`docker compose down`.

## License

PrintPatch 3D is released under the [MIT License](LICENSE).

The libraries it uses keep their own licenses. The browser bundles
[MapLibre GL JS](static/vendor/maplibre-gl-4.7.1/LICENSE.txt) (BSD-3-Clause)
and [three.js](static/vendor/three-0.160.0/LICENSE.txt) (MIT). The Python
dependencies are under MIT, BSD or Apache-2.0 licenses. The Docker image also
installs [osmium-tool](https://osmcode.org/osmium-tool/) from Debian, which
is GPL-3.0; PrintPatch runs it as a separate program.

## Data attribution

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
available under the Open Database License (ODbL), downloaded as
[Geofabrik](https://download.geofabrik.de/) extracts. The base map shows
OpenStreetMap's standard tiles, which your browser loads directly from
OpenStreetMap's tile servers under their
[tile usage policy](https://operations.osmfoundation.org/policies/tiles/);
PrintPatch does not proxy or store them, so a public deployment with many
users should point `static/js/map.js` at its own tile provider. Elevation data is provided by
[Mapzen Terrain Tiles and its source datasets](https://github.com/tilezen/joerd/blob/master/docs/attribution.md).

Models made with PrintPatch 3D contain this data. When you share or sell a
model, or a photo of a print, credit "© OpenStreetMap contributors" and the
elevation sources.
