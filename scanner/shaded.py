"""Relief of the rest of Romania, worked back from shaded pictures.

Heights can be downloaded only for the LAKI III area. RO-LiDAR GeoQuickView (A. Hegyi, arXiv:2606.08876) shows the terrain models
that ANCPI has published for the whole country as relief lit from the north-west. How bright a spot is tells how much the ground
there leans towards the light, so shapes up to some 300 m across can be worked back from the pictures. The lay of the land beyond
that comes from a public elevation model with 30 m cells (AWS Terrain Tiles).
"""
import collections
import functools
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

CELL = 2                    # m
REACH = 400                 # m of picture read around a rectangle: what lies farther does not change it
SMOOTH = 120                # m: shapes are taken from the picture up to about 2.5 times as wide, the rest from the elevation model
STEEPEST = -0.6, 0.45       # slopes away from and towards the light beyond which the pictures are black or white
AT_ONCE = 6                 # requests at a time: the pictures are one person's voluntary work

PICTURES = "https://tiles.arcgis.com/tiles/{}/arcgis/rest/services/{}/MapServer/tile/{}/{}/{}"
ELEVATION = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png"
_LAKI2, _ANCPI = "Q2Kmg0bQDn3rySgn", "wCvLzGFkz06gCfBg"
EDGE = 20037508.342789244   # m: half the width of the Web Mercator map

# lidar: resolution in m of the terrain model shown ("1+5": 1 m, in places 5 m); flat: brightness of level ground;
# gain: brightness for a slope of 1 towards the light; low: m, shapes lower than this are left out, as most are steps of the
# terrain model itself; search: the least search score of a place, given where the judge of coarse relief weighs it (None: the
# usual score and judge); box: west, south, east, north in degrees
Layer = collections.namedtuple("Layer", "lidar owner name zoom flat gain low search box")
LAYERS = (                  # the finest first; each fills what the ones before it leave empty
    Layer("1", _LAKI2, "AR", 16, 146.3, 209, 0, None, (20.67, 45.86, 22.77, 46.70)),
    Layer("1", _LAKI2, "BH", 16, 146.3, 209, 0, None, (21.37, 46.36, 22.83, 47.61)),
    Layer("1", _LAKI2, "HD", 16, 146.3, 209, 0, None, (22.32, 45.23, 23.60, 46.37)),
    Layer("1", _LAKI2, "AB", 16, 146.3, 209, 0, None, (22.66, 45.44, 23.82, 46.59)),
    Layer("1+5", _ANCPI, "1m", 16, 162, 180, 0.7, None, (20.27, 44.04, 29.10, 48.60)),
    Layer("2+5", _ANCPI, "Ro2m", 16, 160, 300, 0.7, -2, (21.75, 43.41, 29.27, 47.80)),
    Layer("3", _LAKI2, "Banat_3_5_H_tif", 16, 146.3, 209, 0.7, None, (20.03, 44.29, 23.06, 46.42)),
    Layer("5", _ANCPI, "Ro5m", 15, 160, 345, 0.7, -0.83, (19.63, 43.37, 30.37, 48.16)),
)
HEIGHTS = "0.5"             # LAKI III, whose heights are read from the tiles
_HERE = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(1)
def zones():
    """Resolution of the terrain model over the country, for the map: one outline for each, in degrees."""
    with open(os.path.join(_HERE, "resolution.geojson")) as f:
        return json.load(f)


@functools.lru_cache(1)
def _strips():
    with open(os.path.join(_HERE, "strips.json")) as f:
        return {(n, e) for n0, e0, n1, e1 in json.load(f) for n in range(n0, n1 + 1) for e in range(e0, e1 + 1)}


def bare(n, e):
    """Is this square kilometre one of those that LAKI III was published without? They are straight strips, 900 m wide, across the
    survey and squares along its border."""
    return (n, e) in _strips()


def zone(lat, lon):
    """Resolution of the terrain model at a point; None outside Romania."""
    from .record import within
    for f in reversed(zones()["features"]):              # the strips without heights lie over the zone of LAKI III
        if sum(within(np.array(ring), lon, lat) for part in f["geometry"]["coordinates"] for ring in part) % 2:
            return f["properties"]["lidar"]
    return None


class Pictures:
    """The relief of a rectangle from the pictures; what was downloaded is kept in a folder."""

    def __init__(self, cache):
        self.cache = cache

    def relief(self, west, south, east, north, report=lambda share: None):
        """Of a rectangle in Stereo 70 (even metres), in cells of 2 m from north to south: heights, slope towards the light, and
        the number of the layer each cell comes from. Without a picture: NaN, NaN and -1."""
        box = west - REACH, south - REACH, east + REACH, north + REACH
        lean, layer = self._lean(*box, report)
        r = REACH // CELL
        inner = slice(r, -r), slice(r, -r)
        if not np.isfinite(lean[inner]).any():
            return np.full_like(lean[inner], np.nan), lean[inner], layer[inner]
        z = _shapes(np.nan_to_num(lean))[inner] + self._land(west, south, east, north)
        return np.where(np.isfinite(lean[inner]), z, np.nan).astype(np.float32), lean[inner], layer[inner]

    # ── slope towards the light ──────────────────────────────────────────────────────────────────────────────────
    def _lean(self, west, south, east, north, report=lambda share: None):
        shape = (north - south) // CELL, (east - west) // CELL
        lean, layer = np.full(shape, np.nan, np.float32), np.full(shape, -1, np.int8)
        (w, e), (s, n) = _degrees([west, west, east, east], [south, north, south, north])
        for i, y in enumerate(LAYERS):
            left = np.isnan(lean)
            if not left.any():
                break
            if y.box[0] > e or y.box[2] < w or y.box[1] > n or y.box[3] < s:
                continue
            rows, cols = np.flatnonzero(left.any(1)), np.flatnonzero(left.any(0))
            r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            grey = self._sampled(PICTURES.format(y.owner, y.name, y.zoom, "{y}", "{x}"), y.name, y.zoom, _grey,
                                 west + c0 * CELL, north - r1 * CELL, west + c1 * CELL, north - r0 * CELL, CELL)
            new = np.clip((grey - y.flat) / y.gain, *STEEPEST)
            use = left[r0:r1, c0:c1] & np.isfinite(new)
            lean[r0:r1, c0:c1][use], layer[r0:r1, c0:c1][use] = new[use], i
            report(np.isfinite(lean).mean())
        return lean, layer

    # ── the lay of the land ──────────────────────────────────────────────────────────────────────────────────────
    def _land(self, west, south, east, north, cell=20):
        """The elevation model without its small shapes, brought to cells of 2 m."""
        far = 3 * SMOOTH // cell * cell + cell
        z = self._sampled(ELEVATION.format("{z}", "{x}", "{y}").replace("{z}", "13"), "elevation", 13, _elevation,
                          west - far, south - far, east + far + cell, north + far + cell, cell).astype(np.float64)
        if np.isnan(z).any():
            z = np.where(np.isnan(z), np.nanmean(z), z)
        r = far // cell
        k = np.exp(-0.5 * (np.arange(-r, r + 1) * cell / SMOOTH) ** 2)
        k /= k.sum()
        for _ in range(2):
            z = np.apply_along_axis(np.convolve, 0, z, k, "valid").T
        size = (east - west) // CELL, (north - south) // CELL
        base, k = z.mean(), CELL / cell
        # the first row of the grid is half a cell below its northern edge, `cell` further north than the rectangle
        return base + np.asarray(Image.fromarray((z - base).astype(np.float32)).transform(
            size, Image.AFFINE, (k, 0, 0, 0, k, 1), Image.BILINEAR))

    # ── web maps ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _sampled(self, address, name, zoom, read, west, south, east, north, cell):
        """A web map brought to square cells of `cell` m in Stereo 70, between its four nearest pixels."""
        from . import pictures
        h, w, knots = round((north - south) / cell), round((east - west) / cell), 33
        e, n = np.meshgrid(np.linspace(west, east, knots), np.linspace(north, south, knots))
        x, y = pictures._to_mercator.transform(e, n)
        pixel = 2 * EDGE / 256 / 2 ** zoom
        col, row = (x + EDGE) / pixel, (EDGE - y) / pixel
        i0, i1, j0, j1 = (int(v) // 256 for v in (col.min() - 1, col.max() + 1, row.min() - 1, row.max() + 1))
        places = [(j, i) for j in range(j0, j1 + 1) for i in range(i0, i1 + 1)]
        with ThreadPoolExecutor(AT_ONCE) as threads:
            jobs = [threads.submit(self._tile, address, name, zoom, *p, read) for p in places]
            try:
                parts = [job.result() for job in jobs]
            except Exception:
                threads.shutdown(cancel_futures=True)        # one could not be fetched: the rest are not asked for in vain
                raise
        whole = np.full((256 * (j1 - j0 + 1), 256 * (i1 - i0 + 1)), np.nan, np.float32)
        for (j, i), part in zip(places, parts):
            if part is not None:
                whole[256 * (j - j0):256 * (j - j0 + 1), 256 * (i - i0):256 * (i - i0 + 1)] = part
        spread = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).transform(
            (w, h), Image.AFFINE, ((knots - 1) / w, 0, 0.5, 0, (knots - 1) / h, 0.5), Image.BILINEAR))
        c, r = spread(col - 256 * i0) - 0.5, spread(row - 256 * j0) - 0.5
        j, i = np.clip(np.floor(r).astype(np.int32), 0, len(whole) - 2), np.clip(np.floor(c).astype(np.int32), 0, whole.shape[1] - 2)
        v, u = r - j, c - i
        return (whole[j, i] * (1 - v) + whole[j + 1, i] * v) * (1 - u) + (whole[j, i + 1] * (1 - v) + whole[j + 1, i + 1] * v) * u

    def _tile(self, address, name, zoom, row, col, read):
        from .tiles import _fetch
        path = os.path.join(self.cache, name, f"{zoom}_{row}_{col}")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not _fetch(address.format(y=row, x=col), path, tries=5):
                open(path, "wb").close()                 # the map has nothing here; remembered, so that it is not asked again
        if not os.path.getsize(path):
            return None
        try:
            with Image.open(path) as picture:
                return read(picture)
        except OSError:                                  # damaged: the next run fetches it again
            os.remove(path)
            raise


def _grey(picture):
    a = np.asarray(picture.convert("RGBA")).astype(np.float32)
    return np.where(a[..., 3] > 250, a[..., :3].mean(2), np.nan)


def _elevation(picture):
    a = np.asarray(picture.convert("RGB")).astype(np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def _degrees(e, n):
    from . import pictures
    lon, lat = pictures.to_wgs.transform(e, n)
    return (min(lon), max(lon)), (min(lat), max(lat))


def _shapes(lean, noise=1.5, pad=64):
    """Heights whose slope towards the light is the given one. Across the light the picture says nothing: there the heights
    follow from the other directions, held back where the slope is only noise. (How much to hold back was set on 170 km2 of the
    Jijia Hills, where the relief is known.)"""
    d = np.pad(lean.astype(np.float64), pad, mode="reflect")
    ky, kx = -np.fft.fftfreq(d.shape[0], CELL)[:, None], np.fft.rfftfreq(d.shape[1], CELL)[None]
    k = np.hypot(kx, ky)
    along = -math.sqrt(0.5) * kx + math.sqrt(0.5) * ky          # the light comes from the north-west
    small = 1 - np.exp(-2 * (math.pi * SMOOTH * k) ** 2)        # the wider shapes are left to the elevation model
    z = np.fft.irfft2(1j * along * small / (2 * np.pi * (along ** 2 + noise * k ** 3 + 1e-11)) * np.fft.rfft2(d), s=d.shape)
    return z[pad:-pad, pad:-pad].astype(np.float32)
