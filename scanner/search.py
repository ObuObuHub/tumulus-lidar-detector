"""First step: the search network looks at every spot of the terrain, 16 m apart, and proposes places."""
import numpy as np
import torch
import torch.nn.functional as F

from .networks import channels_of_map
from .relief import fill

STEP = 8           # cells of 2 m between two looks
FLOOR = -6.0       # looks below this score are never the best view of a mound
APART = 40         # m between two proposals

_dy, _dx = np.mgrid[-20:21, -20:21]
_NEAR = np.hypot(_dy, _dx) <= 20
_PLANE = np.c_[_dy.ravel(), _dx.ravel(), np.ones(_dy.size)].astype(np.float32)
_FIT = np.linalg.pinv(_PLANE).astype(np.float32)


@torch.no_grad()
def propose(area, model, version, report=lambda share: None):
    """Tops of the shapes that may be mounds, as (east, north) in m; also a little outside the requested rectangle."""
    z = area.two
    ok = np.isfinite(z)
    if not ok.any():
        return np.zeros((0, 2))
    z = fill(np.where(ok, z - np.float32(np.median(z[ok])), np.nan))
    views = channels_of_map(torch.from_numpy(z).to(model.device)[None, None])
    rows, cols = _looks(area.y1, z.shape[0], sign=-1), _looks(area.x0, z.shape[1], sign=1)
    if not len(rows) or not len(cols):
        return np.zeros((0, 2))
    total = np.pad(ok.cumsum(0, dtype=np.int64).cumsum(1), ((1, 0), (1, 0)))
    r, c = rows[:, None], cols[None, :]
    share = (total[r + 96, c + 96] - total[r, c + 96] - total[r + 96, c] + total[r, c]) / 96 ** 2
    scores = np.full(share.shape, -np.inf, np.float32)
    looks = views[:, rows[0]:, cols[0]:].unfold(1, 96, STEP).unfold(2, 96, STEP)
    nets = model.search_nets(version)
    for i in range(0, len(rows), 4):
        seen = share[i:i + 4] >= 0.8             # a look needs measured terrain
        if seen.any():
            x = looks[:, i:i + 4].permute(1, 2, 0, 3, 4).reshape(-1, *looks.shape[:1], 96, 96)
            if not seen.all():
                x = x[torch.from_numpy(np.flatnonzero(seen)).to(model.device)]
            scores[i:i + 4][seen] = (sum(net(x) for net in nets) / len(nets)).cpu().numpy()
        report(min(1, (i + 4) / len(rows)))
    best = _best_looks(scores)
    tops = _tops(z, rows[best[:, 0]] + 48, cols[best[:, 1]] + 48)
    return np.c_[area.x0 + 2 * tops[:, 1] + 1, area.y1 - 2 * tops[:, 0] - 1].astype(float)


def _looks(origin, cells, sign):
    """First cells of the 96-cell looks. Their centres lie on a fixed 16 m grid of the map, whatever rectangle is scanned."""
    first = (-(origin + sign * 96)) % 16 if sign > 0 else (origin - 96) % 16
    return np.arange(int(first) // 2, cells - 96 + 1, STEP)


def _best_looks(s):
    """Greedy choice: the best look, then the best one more than APART m away from it, and so on."""
    reach = APART // (2 * STEP)
    near = [(i, j) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) if np.hypot(i, j) * 2 * STEP <= APART]
    free = np.pad(s >= FLOOR, reach)
    out = []
    for k in np.argsort(-s, axis=None, kind="stable"):
        i, j = divmod(int(k), s.shape[1])
        if s[i, j] < FLOOR:
            break
        if free[i + reach, j + reach]:
            out.append((i, j))
            for a, b in near:
                free[i + reach + a, j + reach + b] = False
    return np.array(out, int).reshape(-1, 2)


def _tops(z, row, col, batch=4096):
    """Move each proposal to the highest point of the local relief within 40 m (ground slope removed)."""
    out = []
    z = np.pad(z, 24, mode="edge")
    for i in range(0, len(row), batch):
        r, c = row[i:i + batch] + 24, col[i:i + batch] + 24
        w = np.lib.stride_tricks.sliding_window_view(z, (41, 41))[r - 20, c - 20]
        w = F.avg_pool2d(F.pad(torch.from_numpy(w.copy())[:, None], (4,) * 4, mode="replicate"), 9, 1)[:, 0].numpy()
        flat = w.reshape(len(w), -1)
        flat = flat - (flat @ _FIT.T) @ _PLANE.T
        flat[:, ~_NEAR.ravel()] = -np.inf
        k = flat.argmax(1)
        out.append(np.c_[r - 24 + k // 41 - 20, c - 24 + k % 41 - 20])
    return np.unique(np.concatenate(out), axis=0) if out else np.zeros((0, 2), int)


# ── second look: each top is scored again, exactly centred, in 8 orientations ───────────────────────────────────────
_y, _x = np.mgrid[:146, :146]
_ground = np.c_[_x.ravel(), _y.ravel(), np.ones(_y.size)].astype(float)


def level(crop):
    """146 x 146 heights around their median; gaps follow the general slope of the ground."""
    ok = np.isfinite(crop)
    if not ok.all():
        if ok.sum() < 3:
            return np.zeros(crop.shape, np.float32)
        fit = np.linalg.lstsq(_ground[ok.ravel()], crop[ok], rcond=None)[0]
        crop = np.where(ok, crop, (_ground @ fit).reshape(crop.shape))
    return (crop - np.median(crop)).astype(np.float32)


def look_closer(area, places, model, version, report=lambda share: None, batch=512):
    """Search score of each place (tops from propose)."""
    z = np.pad(area.between(), 73, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(z, (146, 146))
    row = ((area.y1 - 1 - places[:, 1]) / 2).astype(int)
    col = ((places[:, 0] - area.x0 - 1) / 2).astype(int)
    out = np.zeros(len(places), np.float32)
    for i in range(0, len(places), batch):
        w = windows[row[i:i + batch], col[i:i + batch]]
        whole = np.isfinite(w).all((1, 2))
        crops = np.zeros((len(w), 126, 126), np.float32)
        crops[whole] = (w[whole] - w[whole, 73:74, 73:74])[:, 10:136, 10:136]
        for k in np.flatnonzero(~whole):
            crops[k] = level(w[k])[10:136, 10:136]
        out[i:i + batch] = model.search_score(crops, version)
        report(min(1, (i + batch) / len(places)))
    return out
