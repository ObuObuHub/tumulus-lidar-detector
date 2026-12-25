"""Terrain of an area, put together from tiles, and the simple operations on it. Rows run from north to south."""
import math

import numpy as np

MARGIN = 320    # m of terrain read around the requested area, so that places near its edge are judged like all others


class Area:
    """Heights of the rectangle west-east x south-north (m, Stereo 70, even numbers) plus the margin around it.

    one    1 m cells     two    2 m cells     (mean height; NaN where nothing was measured)
    part   measured share of each 1 m cell, 0-1
    """

    def __init__(self, tiles, west, south, east, north, margin=MARGIN):
        self.box = (west, south, east, north)
        self.x0, self.y1 = west - margin, north + margin
        width, height = east - west + 2 * margin, north - south + 2 * margin
        self.one = np.full((height, width), np.nan, np.float32)
        self.two = np.full((height // 2, width // 2), np.nan, np.float32)
        self.part = np.zeros((height, width), np.float32)
        for (n, e), t in tiles.items():
            top, left = self.y1 - (n + 1) * 1000, e * 1000 - self.x0
            _paste(self.one, t.one, top, left)
            _paste(self.two, t.two, top // 2, left // 2)
            _paste(self.part, 1.0 if t.valid is None else t.valid / 4, top, left, 1000)
        self.layer = None                        # number of the picture layer each 2 m cell comes from, -1 = heights; set by complete()

    @property
    def extent(self):
        """The rectangle with its margin."""
        height, width = self.one.shape
        return self.x0, self.y1 - height, self.x0 + width, self.y1

    def beyond(self, published):
        """2 m cells that lie outside the published heights: square kilometres without a tile, and the empty part of the tiles
        along the border of the survey. Gaps inside the survey, such as lakes, stay gaps."""
        h, w = self.two.shape
        rows, cols = (h + 9) // 10, (w + 9) // 10                    # in blocks of 20 m
        gap = np.pad(np.isnan(self.two), ((0, 10 * rows - h), (0, 10 * cols - w)), constant_values=True).reshape(rows, 10, cols, 10).mean((1, 3)) > 0.5
        out, (west, south, east, north) = np.zeros((rows, cols), bool), self.extent
        for n in range(south // 1000, (north - 1) // 1000 + 1):
            for e in range(west // 1000, (east - 1) // 1000 + 1):
                if not all(published(n + a, e + b) for a in (0, -1, 1) for b in (0, -1, 1)):
                    _paste(out, True, (self.y1 - (n + 1) * 1000) // 20, (e * 1000 - self.x0) // 20, 50)
        out &= gap
        while True:                                                  # from there on, through everything empty
            wider = _spread(out) & gap
            if (wider == out).all():
                break
            out = wider
        return np.repeat(np.repeat(_spread(out), 10, 0), 10, 1)[:h, :w] & np.isnan(self.two)

    def complete(self, z, layer, beyond):
        """Take the relief worked back from pictures (see shaded.py) where no heights are published.

        Along the border the pictures are raised or lowered to meet the heights, so that no step shows between them.
        """
        new = beyond & np.isnan(self.two) & np.isfinite(z)
        if not new.any():
            return
        both = np.isfinite(self.two) & np.isfinite(z)
        if both.any():
            z = z + box_mean(box_mean(fill(np.where(both, self.two - z, np.nan)), 12), 12)
        one = enlarge(np.where(np.isfinite(z), z, 0).astype(np.float32))
        self.two = np.where(new, z, self.two).astype(np.float32)
        new1 = np.repeat(np.repeat(new, 2, 0), 2, 1) & (self.part == 0)
        self.one[new1], self.part[new1] = one[new1], 1.0
        self.layer = np.where(new, layer, -1).astype(np.int8)

    def source(self, west, south, east, north):
        """Number of the picture layer most of a rectangle was read from; -1 for heights."""
        if self.layer is None:
            return -1
        a = self.layer[(self.y1 - north) // 2:(self.y1 - south + 1) // 2, (west - self.x0) // 2:(east - self.x0 + 1) // 2]
        return int(np.bincount(a.ravel() + 1).argmax()) - 1

    @staticmethod
    def tiles_needed(west, south, east, north, margin=MARGIN):
        """Keys (north km, east km) of the tiles that touch the rectangle and its margin."""
        return [(n, e) for n in range((south - margin) // 1000, (north + margin - 1) // 1000 + 1)
                for e in range((west - margin) // 1000, (east + margin - 1) // 1000 + 1)]

    def window(self, e, n, half, cell=2):
        """Square of cells reaching `half` cells to each side of the point (e, n); NaN outside the area."""
        grid = self.two if cell == 2 else self.one
        row, col = round((self.y1 - n) / cell) - half, round((e - self.x0) / cell) - half
        return _cut(grid, row, col, 2 * half, np.nan)

    def window2(self, e, n, half):
        """Like window(), 2 m cells, for any whole-metre position."""
        w = self.window(e, n, 2 * half, 1)
        if (round(e) - self.x0) % 2 == 0 and (self.y1 - round(n)) % 2 == 0:
            return self.window(e, n, half)
        p = _cut(self.part, round(self.y1 - n) - 2 * half, round(e - self.x0) - 2 * half, 4 * half, 0.0)
        return pair(w, p)

    def between(self):
        """2 m cells shifted by 1 m, centred on the corners of the usual ones: tops found by the search sit on these corners."""
        part = self.part[1:-1, 1:-1]
        h, w = (k // 2 for k in part.shape)
        share = part.reshape(h, 2, w, 2).sum((1, 3))
        total = (np.nan_to_num(self.one[1:-1, 1:-1]) * part).reshape(h, 2, w, 2).sum((1, 3))
        return np.where(share > 0, total / np.maximum(share, 1e-6), np.nan).astype(np.float32)

    def flat_filled(self, e, n, half):
        """Like window(), with the gaps set to the median height. The judge learned from windows filled like this."""
        w = self.window(e, n, half)
        share = _cut(self.part, round(self.y1 - n) - 2 * half, round(e - self.x0) - 2 * half, 4 * half, 0.0)
        share = share.reshape(2 * half, 2, 2 * half, 2).mean((1, 3))
        return w if share.min() == 1 else (np.nan_to_num(w) * share + (1 - share) * np.nanmedian(w)).astype(np.float32)

    def missing(self, e, n, half):
        """Unmeasured share of the 1 m cells within `half` m of the point, as (square, circle)."""
        p = 1 - _cut(self.part, round(self.y1 - n) - half, round(e - self.x0) - half, 2 * half, 0.0)
        return float(p.mean()), float(p[disc(half)].mean())

    def measured(self, west, south, east, north):
        """Measured share of a rectangle."""
        a = self.part[self.y1 - north:self.y1 - south, west - self.x0:east - self.x0]
        return float(a.mean()) if a.size else 0.0


def _spread(m):
    """The marked cells and their eight neighbours."""
    m = np.pad(m, 1)
    m = m[:, :-2] | m[:, 1:-1] | m[:, 2:]
    return m[:-2] | m[1:-1] | m[2:]


def _paste(grid, tile, top, left, size=None):
    size = size or len(tile)
    r0, r1, c0, c1 = max(0, top), min(grid.shape[0], top + size), max(0, left), min(grid.shape[1], left + size)
    if r1 > r0 and c1 > c0:
        grid[r0:r1, c0:c1] = tile if np.isscalar(tile) else tile[r0 - top:r1 - top, c0 - left:c1 - left]


def _cut(grid, row, col, size, outside):
    if row >= 0 and col >= 0 and row + size <= grid.shape[0] and col + size <= grid.shape[1]:
        return grid[row:row + size, col:col + size]
    out = np.full((size, size), outside, np.float32)
    r0, r1, c0, c1 = max(0, row), min(grid.shape[0], row + size), max(0, col), min(grid.shape[1], col + size)
    if r1 > r0 and c1 > c0:
        out[r0 - row:r1 - row, c0 - col:c1 - col] = grid[r0:r1, c0:c1]
    return out


def pair(one, part):
    """1 m cells -> 2 m cells, each weighted by its measured share."""
    n = len(one) // 2
    share = part.reshape(n, 2, n, 2).sum((1, 3))
    total = (np.where(part > 0, np.nan_to_num(one), 0) * part).reshape(n, 2, n, 2).sum((1, 3))
    return np.where(share > 0, total / np.maximum(share, 1e-6), np.nan).astype(np.float32)


def enlarge(z):
    """2 m cells -> 1 m cells, a quarter of the way to the neighbour."""
    z = np.pad(z, 1, mode="edge")
    for _ in range(2):
        near, far = np.repeat(z[1:-1], 2, 0), np.empty((2 * (len(z) - 2), z.shape[1]), np.float32)
        far[::2], far[1::2] = z[:-2], z[2:]
        z = np.where(np.isfinite(far), 0.75 * near + 0.25 * far, near).T
    return z.astype(np.float32)


_discs = {}


def disc(radius):
    if radius not in _discs:
        y, x = np.mgrid[-radius:radius, -radius:radius] + 0.5
        _discs[radius] = np.hypot(y, x) <= radius
    return _discs[radius]


def box_mean(a, r):
    """Mean over (2r + 1)^2 cells; at the border, over the cells that exist."""
    h, w = a.shape
    base = float(a.flat[0])                      # sums are taken around a reference height, so they stay exact
    s = np.zeros((h + 1, w + 1))
    s[1:, 1:] = (a.astype(np.float64) - base).cumsum(0).cumsum(1)
    y, x = np.arange(h), np.arange(w)
    y0, y1, x0, x1 = np.maximum(y - r, 0), np.minimum(y + r + 1, h), np.maximum(x - r, 0), np.minimum(x + r + 1, w)
    total = s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]
    return (total / ((y1 - y0)[:, None] * (x1 - x0)[None, :]) + base).astype(np.float32)


def fill(z):
    """Fill the gaps with the mean of ever wider surroundings, so that no false step appears at their edge."""
    ok = np.isfinite(z)
    if ok.all():
        return z
    out, done = np.where(ok, z, 0).astype(np.float64), ok.copy()
    base = float(np.median(z[ok])) if ok.any() else 0.0
    a, b = np.where(ok, z - base, 0), ok.astype(np.float64)
    for r in (3, 8, 20, 60, 150):
        total, share = _box_padded(a, r), _box_padded(b, r)
        new = ~done & (share > 0.02)
        out[new] = total[new] / share[new] + base
        done |= new
    out[~done] = base
    return out.astype(np.float32)


def _box_padded(a, r):
    s = np.pad(np.pad(a, r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    w = 2 * r + 1
    return (s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]) / w ** 2


def plane(size, inside=None):
    """Matrix that turns the cells of a size x size window (2 m cells) into the plane a*x + b*y + c through them."""
    y, x = np.mgrid[-size // 2:size // 2, -size // 2:size // 2] * 2.0 + 1
    m = np.ones((size, size), bool) if inside is None else inside(np.hypot(y, x))
    return np.linalg.pinv(np.c_[x[m], y[m], np.ones(m.sum())]), m


_RING, _RING_MASK = plane(100, lambda r: (r >= 30) & (r <= 100))


def slope(window):
    """Slope of the ground around a place, in degrees: the plane through the ring 30-100 m away (100 x 100 cells of 2 m)."""
    z = window[_RING_MASK]
    ok = np.isfinite(z)
    if ok.mean() < 0.5:
        return float("nan")
    fit = _RING if ok.all() else np.linalg.pinv(np.linalg.pinv(_RING)[ok])
    a, b, _ = fit @ (z[ok].astype(np.float64) - float(z[ok].mean()))
    return math.degrees(math.atan(math.hypot(a, b)))


def shade(z, cell=1.0, exaggeration=6.0):
    """Relief lit from the north-west, 0-255, so that mounds look raised."""
    gy, gx = np.gradient(z, cell)
    steep, aspect = np.arctan(exaggeration * np.hypot(gx, gy)), np.arctan2(gy, -gx)
    light = np.cos(steep) + np.sin(steep) * np.cos(math.radians(135) - aspect)
    return (np.clip(light * math.sqrt(0.5), 0, 1) * 255).astype(np.uint8)
