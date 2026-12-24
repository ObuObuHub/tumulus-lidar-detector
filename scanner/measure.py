"""Second step: 24 measurements of each proposed place - its shape, its size and the ground around it."""
import math
from collections import deque

import numpy as np
from PIL import Image, ImageFilter

from .relief import box_mean, slope

NAMES = ("search shape match match_scale profile height_profile centre closed asymmetry edge dome uneven ring ring_even "
         "dome3 dome10 height width steep rough_fine rough_wide slope gap80 gap200").split()

DITCH = -0.25      # m below the local ground: a ditch, levelled before the comparison with the reference shape
FAINT = 0.15       # m: below this there is no shape to measure

_y, _x = np.mgrid[-80:80, -80:80] * 2.0 + 1
_r = np.hypot(_y, _x)
_AROUND = (_r >= 40) & (_r <= 140)


def measure(window, crop, gaps, model):
    """Measurements of one place, except the first two, which come from the networks.

    window  160 x 160 cells of 2 m around it, without gaps     crop  146 x 146 cells centred exactly on it
    """
    relief = window - box_mean(box_mean(box_mean(window, 15), 15), 15)
    top = _top(relief, 80, 80)
    profile, height_profile, centre = _profile(relief, top, model.shapes["rings"])
    distance = 40.0
    if profile is not None:
        d = profile[1:] - model.shapes["profile_mean"]
        distance = min(math.sqrt(max(0.0, d @ model.shapes["profile_inverse"] @ d)), 40.0)
    closed, asymmetry, edge = _outline(relief, top)
    match, scale = _match(relief, model.shapes)
    height, width = size(crop)
    smooth = box_mean(window, 5)
    return [math.log10(max(match, 1.0)), scale, distance, math.log10(max(height_profile, 0.01)), centre, closed, asymmetry, edge,
            *_curvature(window[60:100, 60:100]), height, width, math.log(max(height, 0.05) / max(width, 2)),
            math.log(float((window - smooth)[_AROUND].std()) + 0.005),
            math.log(float((smooth - box_mean(window, 30))[_AROUND].std()) + 0.01), slope(window[30:130, 30:130]), *gaps]


# ── size ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
_gy, _gx = np.mgrid[-75:75, -75:75] + 0.5
_gr = np.hypot(_gy, _gx)
_ground = (_gr >= 45) & (_gr <= 70)
_design = np.c_[_gx.ravel(), _gy.ravel(), np.ones(_gr.size)]
_ground_fit = np.linalg.pinv(_design[_ground.ravel()])


def size(crop):
    """(height, width at half height) in m, above the plane through the ground 45-70 m away."""
    c = len(crop) // 2
    z = np.repeat(np.repeat(np.asarray(crop, float)[c - 38:c + 38, c - 38:c + 38], 2, 0), 2, 1)[1:151, 1:151]
    z = z - (_design @ (_ground_fit @ z[_ground])).reshape(z.shape)
    s = np.pad(np.pad(z, ((3, 2), (3, 2)), mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = ((s[5:, 5:] - s[:-5, 5:] - s[5:, :-5] + s[:-5, :-5]) / 25)[:150, :150]
    k = np.unravel_index(np.where(_gr <= 12, s, -9).argmax(), s.shape)
    height, far = float(s[k]), np.hypot(_gy - _gy[k], _gx - _gx[k])
    for r in range(2, 60):
        if s[(far >= r - 1) & (far < r + 1)].mean() < height / 2:
            return height, 2 * r
    return height, 120


# ── shape ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _top(relief, y, x):
    near = relief[y - 10:y + 11, x - 10:x + 11]
    i, j = np.unravel_index(near.argmax(), near.shape)
    return y - 10 + i, x - 10 + j


_dy, _dx = np.mgrid[-20:21, -20:21] * 2.0
_dr = np.hypot(_dy, _dx)
_cy, _cx = np.mgrid[-25:26, -25:26]
_cr = np.hypot(_cy, _cx) * 2.0


def _profile(relief, top, rings):
    """Mean height on rings of 2 m around the top, scaled to 1; its height; how far the centre stands above the ground."""
    w = relief[top[0] - 20:top[0] + 21, top[1] - 20:top[1] + 21]
    p = np.array([w[(_dr >= a) & (_dr < b)].mean() for a, b in zip(rings[:-1], rings[1:])], float)
    ground = p[-3:].mean()
    height, centre = float(p[0] - ground), float(w[_dr <= 8].mean() - ground)
    return ((p - ground) / height if height >= FAINT else None), height, centre


def _outline(relief, top):
    """Outline at half height: does it close within 50 m, how asymmetric it is, how irregular its edge is."""
    w = relief[top[0] - 25:top[0] + 26, top[1] - 25:top[1] + 26]
    ground = float(np.median(w[_cr > 40]))
    height = float(w[25, 25]) - ground
    if height < FAINT:
        return 0.0, 1.0, 6.0
    high = (w - ground) / height >= 0.5
    body, queue = np.zeros((51, 51), bool), deque([(25, 25)])
    body[25, 25] = True
    while queue:
        y, x = queue.popleft()
        for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= a < 51 and 0 <= b < 51 and high[a, b] and not body[a, b]:
                body[a, b] = True
                queue.append((a, b))
    cells = int(body.sum())
    if cells < 5 or body[0].any() or body[-1].any() or body[:, 0].any() or body[:, -1].any():
        return 0.0, 1.0, 6.0
    around = int((body[1:] != body[:-1]).sum() + (body[:, 1:] != body[:, :-1]).sum())
    y, x = (a.astype(float) for a in np.nonzero(body))
    my, mx = y.mean(), x.mean()
    angle = 0.5 * math.atan2(2 * ((y - my) * (x - mx)).mean(), ((x - mx) ** 2).mean() - ((y - my) ** 2).mean() + 1e-12)

    def mirrored(t):
        c, s = math.cos(t), math.sin(t)
        d = c * (y - my) - s * (x - mx)
        a, b = np.rint(y - 2 * d * c).astype(int), np.rint(x + 2 * d * s).astype(int)
        inside = (a >= 0) & (a < 51) & (b >= 0) & (b < 51)
        return 1.0 - body[a[inside], b[inside]].sum() / cells

    return 1.0, float(mirrored(angle) + mirrored(angle + math.pi / 2)) / 2, min(around ** 2 / (4 * math.pi * cells), 6.0)


def _match(relief, shapes):
    """Best agreement with the mean shape of known mounds, at three sizes, against the unevenness of the ground."""
    z = np.where(relief < DITCH, 0.0, relief)
    noise = float(np.std(z[np.abs(z) < 1.0])) + 1e-9
    seen, best, scale = np.fft.rfft2(z), -9.0, 1.0
    for s, spectrum, r in _templates(shapes, z.shape):
        answer = np.roll(np.fft.irfft2(seen * spectrum, s=z.shape), (r, r), (0, 1))[74:87, 74:87].max() / noise
        if answer > best:
            best, scale = float(answer), s
    return best, scale


_cache = {}


def _templates(shapes, size):
    if size not in _cache:
        rings, middle, out = shapes["rings"], shapes["template"], []
        for s in (0.6, 1.0, 1.6):
            r = int(40.0 * s / 2)
            y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
            k = np.interp(np.hypot(x, y) * 2.0 / s, (rings[:-1] + rings[1:]) / 2, middle, right=0.0)
            k -= k.mean()
            k /= math.sqrt(float((k * k).sum())) + 1e-12
            pad = np.zeros(size)
            pad[:len(k), :len(k)] = k
            out.append((s, np.conj(np.fft.rfft2(pad)), r))
        _cache[size] = out
    return _cache[size]


def _bend(z):
    """Largest and smallest curvature of a surface."""
    gy, gx = np.gradient(z, 2.0)
    yy, _ = np.gradient(gy, 2.0)
    xy, xx = np.gradient(gx, 2.0)
    mean, half = (xx + yy) / 2.0, np.sqrt(np.clip(((xx - yy) / 2.0) ** 2 + xy ** 2, 0, None))
    return mean + half, mean - half


_ANGLES = 2 * np.pi * np.arange(24) / 24
_middle = (slice(8, 33), slice(8, 33))


def _curvature(z):
    """Is the ground domed in every direction (three smoothings), and is there a drop all around it? (40 x 40 cells)"""
    high, low = _bend(box_mean(z, 3))
    dome, uneven = -float(np.percentile(high[_middle], 5)), float(np.percentile((high - low)[_middle], 95))
    dome3, dome10 = (-float(np.percentile(_bend(box_mean(z, r))[0][_middle], 5)) for r in (1, 5))
    s = box_mean(z, 2)
    best = None
    for r in range(3, 11):
        y, x = np.rint(20 + r * np.sin(_ANGLES)).astype(int), np.rint(20 + r * np.cos(_ANGLES)).astype(int)
        drop = float(s[20, 20]) - s[y, x].astype(float)
        if best is None or drop.mean() > best.mean():
            best = drop
    even = min(max(0.0, best.min()) / best.mean(), 3.0) if best.mean() > 1e-6 else 0.0
    return dome, uneven, float((best > 0.10).mean()), float(even), dome3, dome10


# ── the four views read by the shape network ─────────────────────────────────────────────────────────────────────────
def _mean32(a, r):
    """Local mean with single-precision sums. The network has learned from views computed exactly like this."""
    h, w = a.shape
    s = np.zeros((h + 1, w + 1))
    s[1:, 1:] = np.cumsum(np.cumsum(a, 0), 1)
    y, x = np.arange(h), np.arange(w)
    y0, y1, x0, x1 = np.maximum(y - r, 0), np.minimum(y + r + 1, h), np.maximum(x - r, 0), np.minimum(x + r + 1, w)
    total = s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]
    return (total / ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float64)).astype(np.float32)


def _picture(view):
    """View -> 128 x 128 picture with even use of the grey levels."""
    lo, hi = np.percentile(view, 2), np.percentile(view, 98)
    if hi - lo < 1e-9:
        return None
    grey = np.clip((view - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    p = np.asarray(Image.fromarray(grey).resize((128, 128)).filter(ImageFilter.GaussianBlur(0.8)), np.uint8)
    share = np.bincount(p.ravel(), minlength=256).astype(np.float64).cumsum()
    return (share[p] / share[-1] * 255).astype(np.uint8)


_SUN = [math.radians(360 - a + 90) for a in (315, 45, 135, 225, 270, 0)]


def stamp(z):
    """Four views of 40 x 40 cells: light from six sides, local relief, slope, roughness. None if the ground is flat glass."""
    gy, gx = np.gradient(z, 2.0)
    steep, aspect, light, up = np.arctan(np.hypot(gx, gy)), np.arctan2(-gy, gx), np.zeros_like(z), math.radians(35)
    for sun in _SUN:
        light += np.clip(np.sin(up) * np.cos(steep) + np.cos(up) * np.sin(steep) * np.cos(sun - aspect), 0, 1)
    mean, square = _mean32(z, 2), _mean32(z * z, 2)
    views = (light / 6, z - _mean32(_mean32(_mean32(z, 15), 15), 15), np.hypot(gx, gy),
             np.sqrt(np.clip(square - mean * mean, 0, None)))
    pictures = [_picture(v) for v in views]
    return None if any(p is None for p in pictures) else np.stack(pictures)


def stamps(window):
    """Views of the place and of the eight points 12 m around it (the window has 160 x 160 cells)."""
    out = (stamp(window[60 + a:100 + a, 60 + b:100 + b]) for a in (-6, 0, 6) for b in (-6, 0, 6))
    return [s for s in out if s is not None]
