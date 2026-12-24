"""Pictures for people: the relief of the scanned ground laid over the map, and a close view of each place."""
import base64
import io
import math
import zlib

import numpy as np
from PIL import Image
from pyproj import Transformer

from .relief import box_mean, fill, shade

STEREO70, WGS84, MERCATOR = 3844, 4326, 3857
to_wgs = Transformer.from_crs(STEREO70, WGS84, always_xy=True)          # east, north -> lon, lat
from_wgs = Transformer.from_crs(WGS84, STEREO70, always_xy=True)
_to_mercator = Transformer.from_crs(STEREO70, MERCATOR, always_xy=True)
_from_mercator = Transformer.from_crs(MERCATOR, STEREO70, always_xy=True)
_mercator_to_wgs = Transformer.from_crs(MERCATOR, WGS84, always_xy=True)

NEAR = 110      # m shown on each side of a place
BLOCK = 80      # m of ground on each side of a place in the view in 3D


def close_view(area, e, n, pixels=300):
    """Relief 220 x 220 m around a place, lit from the north-west (JPEG)."""
    z = area.window(e, n, NEAR + 10, 1)
    picture = shade(box_mean(fill(z), 1))
    picture[np.isnan(z)] = 90
    out = io.BytesIO()
    Image.fromarray(picture[10:-10, 10:-10]).resize((pixels, pixels), Image.BICUBIC).save(out, "JPEG", quality=82)
    return out.getvalue()


def profiles(area, e, n, half=74, step=2):
    """Heights along the west-east and the north-south line through the place, in cm above the ground around it."""
    z = area.window(e, n, half + 1, 1)
    if not np.isfinite(z).any():
        return []
    z = fill(z)
    y, x = np.mgrid[-half - 1:half + 1, -half - 1:half + 1] + 0.5
    far = np.hypot(y, x)
    ring = (far >= 45) & (far <= 70)
    fit = np.linalg.lstsq(np.c_[x[ring], y[ring], np.ones(ring.sum())], z[ring], rcond=None)[0]
    z = z - (fit[0] * x + fit[1] * y + fit[2])
    out = []
    for a in (z, z.T):
        line = a[half - 1:half + 3].mean(0)[1:-1]
        out.append([int(round(100 * v)) for v in line[: len(line) // step * step].reshape(-1, step).mean(1)])
    return out


def block(area, e, n):
    """Heights of 160 x 160 m around a place, for the view in 3D: 1 m cells, in steps above the lowest one.

    Every cell holds the difference from its western neighbour (16 bits), which packs well. The highest bit of the
    height marks cells where nothing was measured and the height is only filled in.
    """
    z = area.window(e, n, BLOCK, 1)
    gap, z = np.isnan(z), box_mean(fill(z), 1)
    step = max(0.002, float(np.ptp(z)) / 32767)
    v = np.rint((z - z.min()) / step).astype(np.uint16) | gap.astype(np.uint16) << 15
    return {"step": step, "data": base64.b64encode(zlib.compress(np.diff(v, axis=1, prepend=0).astype("<u2").tobytes(), 9)).decode()}


def overlay(area, piece, metres=1.5):
    """Relief of a piece as a picture that fits the map (WebP, transparent where nothing was measured) and its bounds.

    Web maps use another projection than the terrain, turned by about one degree here, so every pixel is looked up.
    """
    west, south, east, north = piece
    ring = [(e, n) for e in (west, (west + east) / 2, east) for n in (south, (south + north) / 2, north)]
    x, y = _to_mercator.transform(*np.array(ring, float).T)
    left, right, bottom, top = x.min() - 10, x.max() + 10, y.min() - 10, y.max() + 10
    stretch = (right - left) / (east - west)
    size = max(2, round((right - left) / (metres * stretch))), max(2, round((top - bottom) / (metres * stretch)))
    # exact positions on a coarse net, linear between its knots
    k = 33
    gx, gy = np.meshgrid(np.linspace(left, right, k), np.linspace(top, bottom, k))
    e, n = _from_mercator.transform(gx, gy)
    grid = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).transform(
        size, Image.AFFINE, ((k - 1) / size[0], 0, 0.5, 0, (k - 1) / size[1], 0.5), Image.BILINEAR))
    col, row = grid(e - area.x0), grid(area.y1 - n)
    light = shade(box_mean(fill(area.one), 1))
    r, c = np.clip(row.astype(int), 0, light.shape[0] - 1), np.clip(col.astype(int), 0, light.shape[1] - 1)
    over = 2 * metres                            # neighbouring pieces overlap a little, so that no seam shows
    inside = (row >= area.y1 - north - over) & (row < area.y1 - south + over) & (col >= west - area.x0 - over) & (col < east - area.x0 + over)
    alpha = np.where(inside & (area.part[r, c] > 0), 255, 0).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(np.dstack([light[r, c], alpha]), "LA").convert("RGBA").save(out, "WEBP", quality=72, alpha_quality=60, method=3)
    (w, s), (e, n) = _mercator_to_wgs.transform(left, bottom), _mercator_to_wgs.transform(right, top)
    return out.getvalue(), [[round(s, 7), round(w, 7)], [round(n, 7), round(e, 7)]]


def outline(west, south, east, north):
    """Corners of a Stereo 70 rectangle as [lat, lon], with points along the sides."""
    side = np.linspace(0, 1, 5)[:-1]
    e = np.r_[west + (east - west) * side, east + 0 * side, east - (east - west) * side, west + 0 * side]
    n = np.r_[south + 0 * side, south + (north - south) * side, north + 0 * side, north - (north - south) * side]
    lon, lat = to_wgs.transform(e, n)
    return [[round(a, 6), round(b, 6)] for a, b in zip(lat, lon)]


def data_uri(content, kind="jpeg"):
    return f"data:image/{kind};base64," + base64.b64encode(content).decode()
