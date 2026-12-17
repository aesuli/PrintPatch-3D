"""Shared test builders: a local metric frame, OSM-like features, scenes, parts.

Tests describe geometry in metres east and north of an origin; a ``Frame``
turns that into the lon/lat the services take.
"""
import io
import math
import zipfile
from typing import Callable
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

from app.services.geo import BBoxMetrics
from app.services.dem import _triangulated_dem_interpolator
from app.services.geo import _origin
from app.services.parts import PART_COLORS
from app.services.scene import Scene

METRES_PER_DEGREE = 111_195.0  # one degree of latitude


def tags(given: dict | None = None, **values) -> dict[str, str]:
    """OSM tags from a dict and keywords: ``roof__shape="gabled"`` is ``roof:shape``."""
    return {**(given or {}), **{key.replace("__", ":"): str(value) for key, value in values.items()}}


class Frame:
    """Metres east (x) and north (y) of an origin, as lon/lat."""

    def __init__(self, lon0: float, lat0: float):
        self.lon0, self.lat0 = lon0, lat0
        self.m_per_deg_lon = METRES_PER_DEGREE * math.cos(math.radians(lat0))
        self.m_per_deg_lat = METRES_PER_DEGREE

    def ll(self, x: float, y: float) -> list[float]:
        return [self.lon0 + x / self.m_per_deg_lon, self.lat0 + y / self.m_per_deg_lat]

    def xy(self, point) -> tuple[float, float]:
        """Metres from the origin of a DEM point dict or a (lon, lat) pair."""
        lon, lat = (point["lon"], point["lat"]) if isinstance(point, dict) else point[:2]
        return (lon - self.lon0) * self.m_per_deg_lon, (lat - self.lat0) * self.m_per_deg_lat

    def bbox(self, x0: float, y0: float, x1: float, y1: float) -> BBoxMetrics:
        (west, south), (east, north) = self.ll(x0, y0), self.ll(x1, y1)
        return BBoxMetrics.from_bbox(west, south, east, north)

    def square_bbox(self, half: float) -> BBoxMetrics:
        """The bbox reaching ``half`` metres each way from the origin."""
        return self.bbox(-half, -half, half, half)

    def dem(self, height: float | Callable[[float, float], float], x0: float, y0: float,
            x1: float, y1: float, step: float) -> list[dict[str, float]]:
        """DEM points every ``step`` metres; ``height`` is a value or f(x, y)."""
        at = height if callable(height) else (lambda _x, _y: height)
        nx, ny = int(round((x1 - x0) / step)), int(round((y1 - y0) / step))
        points = []
        for j in range(ny + 1):
            for i in range(nx + 1):
                x, y = x0 + i * step, y0 + j * step
                lon, lat = self.ll(x, y)
                points.append({"lon": lon, "lat": lat, "elev": float(at(x, y))})
        return points

    def ring(self, x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        """A closed rectangle, counter-clockwise from the south-west corner."""
        return [self.ll(x0, y0), self.ll(x1, y0), self.ll(x1, y1), self.ll(x0, y1), self.ll(x0, y0)]

    def point(self, x: float, y: float, tag_dict: dict | None = None, **tag_values) -> dict:
        """A Point feature at (x, y) metres."""
        return {"type": "Feature", "geometry": {"type": "Point", "coordinates": self.ll(x, y)},
                "properties": {"tags": tags(tag_dict, **tag_values)}}

    def surface(self, bbox: BBoxMetrics, points) -> Callable[[float, float], float]:
        """Height at (x, y) metres of the terrain the mesher would triangulate
        from ``points`` (grid and added points alike)."""
        elevation = _triangulated_dem_interpolator(_origin(bbox), points)
        return lambda x, y: elevation(*self.ll(x, y))

    def line(self, points, tag_dict: dict | None = None, **tag_values) -> dict:
        """A LineString feature through ``points`` (metres)."""
        return {"type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [self.ll(*p) for p in points]},
                "properties": {"tags": tags(tag_dict, **tag_values)}}

    def area(self, ring, osm_id: int | None = None, tag_dict: dict | None = None, **tag_values) -> dict:
        """A Polygon feature: ``ring`` is lon/lat (from ``ring()``) or x0, y0, x1, y1."""
        if len(ring) == 4 and not isinstance(ring[0], (list, tuple)):
            ring = self.ring(*ring)
        properties = {"tags": tags(tag_dict, **tag_values)}
        if osm_id is not None:
            properties.update(osm_id=osm_id, osm_type="way")
        return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": properties}


def flat_patch() -> tuple[BBoxMetrics, list[dict[str, float]]]:
    """A flat 0.01° patch (about 790 × 1 110 m) at sea level, DEM at its corners."""
    bbox = BBoxMetrics.from_bbox(10.0, 45.0, 10.01, 45.01, "high")
    dem = [{"lon": lon, "lat": lat, "elev": 0.0}
           for lon, lat in ((10.0, 45.0), (10.01, 45.0), (10.01, 45.01), (10.0, 45.01))]
    return bbox, dem


def make_scene(*features) -> Scene:
    return Scene.from_geojson({"type": "FeatureCollection", "features": list(features)})


def paint(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    """Give every face of ``mesh`` the identity colour of part ``name``."""
    mesh.visual.face_colors = np.tile(np.asarray(PART_COLORS[name], np.uint8), (len(mesh.faces), 1))
    return mesh


def read_3mf(source) -> tuple[dict[str, str], list[str], str]:
    """A 3MF file (path or bytes): material colours by name, object names, slot config."""
    data = source if isinstance(source, bytes) else open(source, "rb").read()
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        root = ET.fromstring(package.read("3D/3dmodel.model"))
        config = (package.read("Metadata/model_settings.config").decode()
                  if "Metadata/model_settings.config" in package.namelist() else "")
    colours = {b.attrib["name"]: b.attrib["displaycolor"] for b in root.findall(".//m:basematerials/m:base", ns)}
    objects = [o.attrib["name"] for o in root.findall(".//m:resources/m:object", ns) if o.find("m:mesh", ns) is not None]
    return colours, objects, config


def part(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    """The faces of one part, picked by its identity colour."""
    colour = tuple(PART_COLORS[name][:3])
    faces = [i for i, c in enumerate(mesh.visual.face_colors) if tuple(c[:3]) == colour]
    return mesh.submesh([faces], append=True, repair=False) if faces else trimesh.Trimesh()


# The small London patch the API tests ask for, with the OSM and DEM data
# the ``client`` fixture serves for it.
API_PATCH = {
    "patch": {
        "center": {"lon": -0.1275, "lat": 51.5008},
        "width_m": 13.84, "height_m": 22.24, "rotation_deg": 0,
    },
}

API_BUILDING = {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": [[
        [-0.1276, 51.5007], [-0.1274, 51.5007],
        [-0.1274, 51.5009], [-0.1276, 51.5009], [-0.1276, 51.5007],
    ]]},
    "properties": {"osm_id": 1, "osm_type": "way",
                   "tags": {"building": "apartments", "height": "14"}},
}
API_ROAD = {
    "type": "Feature",
    "geometry": {"type": "LineString", "coordinates": [[-0.1276, 51.5008], [-0.1274, 51.5008]]},
    "properties": {"osm_id": 2, "osm_type": "way", "tags": {"highway": "residential"}},
}
API_DEM = [
    {"lat": 51.5007, "lon": -0.1276, "elev": 10.0},
    {"lat": 51.5008, "lon": -0.1275, "elev": 12.0},
    {"lat": 51.5009, "lon": -0.1274, "elev": 15.0},
]


# A 22 m patch in London on a 3 × 3 DEM rising north-east, with one house:
# the small fixture most mesh tests build on.
def london_bbox():
    w, s, e, n = -0.1276, 51.5007, -0.1274, 51.5009
    return BBoxMetrics.from_bbox(w, s, e, n)


def london_building():
    lon, lat = -0.1275, 51.5008
    d = 0.00005
    ring = [
        [lon - d, lat - d], [lon + d, lat - d],
        [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d],
    ]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "osm_id": 42,
            "osm_type": "way",
            "tags": {"building": "house", "height": "9.5"},
        },
    }


def london_dem():
    lons = [-0.1276, -0.1275, -0.1274]
    lats = [51.5007, 51.5008, 51.5009]
    out = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            out.append({"lat": lat, "lon": lon, "elev": float(i * 2 + j)})
    return out


def interface_vertex_ratio(mesh, feature_class):
    colors = mesh.visual.face_colors

    def by_color(name):
        selected = [
            index for index, color in enumerate(colors)
            if tuple(color) == tuple(PART_COLORS[name])
        ]
        return mesh.submesh([selected], append=True, repair=False)

    element = by_color(feature_class)
    terrain = by_color("terrain")
    bottom_by_xy = {}
    for x, y, z in element.vertices:
        key = (round(float(x), 5), round(float(y), 5))
        bottom_by_xy[key] = min(float(z), bottom_by_xy.get(key, math.inf))
    terrain_vertices = {
        tuple(round(float(value), 5) for value in vertex)
        for vertex in terrain.vertices
    }
    shared = sum(
        (*xy, round(z, 5)) in terrain_vertices
        for xy, z in bottom_by_xy.items()
    )
    return shared / max(len(bottom_by_xy), 1)


def assert_separate_watertight_parts(mesh, required_classes):
    components = mesh.split()
    component_classes = []
    for component in components:
        assert component.is_watertight
        colors = {tuple(color) for color in component.visual.face_colors}
        assert len(colors) == 1
        color = next(iter(colors))
        component_classes.append(
            next(name for name, rgba in PART_COLORS.items() if tuple(rgba) == color)
        )
    assert len(components) >= len(required_classes)
    assert set(required_classes) <= set(component_classes)
    return components
