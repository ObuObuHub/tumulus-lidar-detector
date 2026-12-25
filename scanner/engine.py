"""The whole chain on one piece of terrain: propose places, measure them, judge them."""
import numpy as np

from . import judge, measure, search, shaded
from .relief import Area, box_mean, fill
from .tiles import DownloadError

PIECE = 5000    # m: large areas are scanned in squares cut along a fixed grid, so any request gives the same places
BESIDE = 30     # m: proposals this close together are the same place
TWINS = 80      # m: up to here, two places are two mounds only if the ground drops between them
DIP = 0.2       # m


def pieces(west, south, east, north):
    """The requested rectangle, cut along the 5 km lines of the map, row by row from the north-west."""
    xs = [west, *range((west // PIECE + 1) * PIECE, east, PIECE), east]
    ys = [south, *range((south // PIECE + 1) * PIECE, north, PIECE), north]
    return [(a, c, b, d) for c, d in reversed(list(zip(ys, ys[1:]))) for a, b in zip(xs, xs[1:])]


def read(piece, tiles, report=lambda step, share: None):
    """Terrain of one piece and the state of its square kilometres: heights where they are published, elsewhere the relief worked
    back from pictures.

    A square is [north km, east km, state, measured share, km2 inside the piece, resolution of the terrain model in m], where
    state is "scanned", "outside" (there is no terrain there) or "failed" (there is, but it could not be fetched).
    """
    west, south, east, north = piece
    loaded, failed = tiles.load(Area.tiles_needed(*piece), lambda done, total: report("terrain", done / total))
    area, squares, lost = Area(loaded, *piece), [], False
    if tiles.pictures:
        beyond = area.beyond(lambda n, e: tiles.exists(n, e) and not shaded.bare(n, e))
        if beyond.any():
            try:
                z, _, layer = tiles.pictures.relief(*area.extent, lambda share: report("terrain", share))
                area.complete(z, layer, beyond)
            except DownloadError as e:
                print(e, flush=True)
                lost = True
    for n in range(south // 1000, (north - 1) // 1000 + 1):
        for e in range(west // 1000, (east - 1) // 1000 + 1):
            box = max(west, e * 1000), max(south, n * 1000), min(east, e * 1000 + 1000), min(north, n * 1000 + 1000)
            share = area.measured(*box)
            empty = (n, e) not in loaded or shaded.bare(n, e)
            state = "failed" if (n, e) in failed or lost and empty else "scanned" if (n, e) in loaded or share else "outside"
            squares.append([n, e, state, round(share, 3), (box[2] - box[0]) * (box[3] - box[1]) / 1e6, lidar(area, *box)])
    return area, squares


def lidar(area, west, south, east, north):
    """Resolution of the terrain model that a rectangle was read from."""
    source = area.source(west, south, east, north)
    return shaded.HEIGHTS if source < 0 else shaded.LAYERS[source].lidar


def layers(area, places):
    """The picture layer each place was read from; None where the heights themselves are published."""
    numbers = [area.source(*(int(v) for v in (e - 20, n - 20, e + 20, n + 20))) for e, n in places]
    return [shaded.LAYERS[i] if i >= 0 else None for i in numbers]


def find(area, piece, model, report=lambda step, share: None):
    """Places of one piece that may be mounds, best first."""
    west, south, east, north = piece
    if not np.isfinite(area.two).any():
        return []
    version = model.version_for(west, south)     # pieces never cross a 10 km line
    report("search", 0)
    xy = search.propose(area, model, version, lambda share: report("search", 0.65 * share))
    xy = xy[_inside(xy, west - TWINS, south - TWINS, east + TWINS, north + TWINS)]
    first = search.look_closer(area, xy, model, version, lambda share: report("search", 0.65 + 0.35 * share))
    good = first >= [model.limits["propose"] if y is None or y.search is None else y.search for y in layers(area, xy)]
    xy, first = xy[good], first[good]
    xy = xy[distinct(xy, first)]
    report("measure", 0)
    x = assess(area, xy, model, version, lambda share: report("measure", share))
    read = layers(area, xy)
    coarse = np.array([y is not None and y.search is not None for y in read], bool)
    score = np.where(coarse, judge.score(x, model.coarse), judge.score(x, model.judges[version])) if len(x) else np.zeros(0)
    ok = np.isfinite(score) & ~judge.has_gaps(x) & (score >= model.limits["look"])
    ok &= x[:, measure.NAMES.index("width")] >= model.limits["narrow"]
    ok &= ~(np.round(x[:, measure.NAMES.index("height")], 1) < [-np.inf if y is None else y.low for y in read])
    xy, x, score = xy[ok], x[ok], score[ok]
    keep = [i for i in mounds(area, xy, distinct(xy, score)) if _inside(xy[i:i + 1], *piece)[0]]
    return [judge.place(*xy[i], x[i], float(score[i]), model) for i in keep]


def _inside(xy, west, south, east, north):
    return (xy[:, 0] >= west) & (xy[:, 0] < east) & (xy[:, 1] >= south) & (xy[:, 1] < north)


def distinct(xy, score, apart=BESIDE):
    """Indices of the places left when only the best of those close together is kept, best first."""
    kept, cells = [], {}
    for i in np.argsort(-score, kind="stable"):
        e, n = xy[i]
        a, b = int(e // apart), int(n // apart)
        near = (j for u in (-1, 0, 1) for v in (-1, 0, 1) for j in cells.get((a + u, b + v), ()))
        if all(np.hypot(*(xy[j] - xy[i])) > apart for j in near):
            kept.append(int(i))
            cells.setdefault((a, b), []).append(i)
    return kept


def mounds(area, xy, order):
    """Drop a place when the ground does not drop between it and a better one: it lies on the foot of the same mound."""
    kept = []
    for i in order:
        if all(np.hypot(*(xy[i] - xy[j])) > TWINS or dip(area, xy[i], xy[j]) >= DIP for j in kept):
            kept.append(i)
    return kept


def dip(area, a, b, reach=100):
    """How far the ground drops between two places, in m, below the lower of their tops."""
    e, n = np.rint((a + b) / 2)
    z = fill(area.window(e, n, reach, 1)).astype(np.float64)
    y, x = np.mgrid[-reach:reach, -reach:reach] + 0.5
    ring = (np.hypot(y, x) >= 60) & (np.hypot(y, x) <= 95)
    fit = np.linalg.lstsq(np.c_[x[ring], y[ring], np.ones(ring.sum())], z[ring], rcond=None)[0]
    z = box_mean(z - (fit[0] * x + fit[1] * y + fit[2]), 2)
    tops = []
    for east, north in (a, b):
        near = np.where(np.hypot(y - (n - north), x - (east - e)) <= 8, z, -np.inf)
        tops.append(np.unravel_index(near.argmax(), z.shape))
    row, col = (np.rint(np.linspace(*side, 80)).astype(int) for side in zip(*tops))
    return min(z[t] for t in tops) - z[row, col].min()


def assess(area, places, model, version, report=lambda share: None):
    """24 measurements for each place (east, north); NaN where too little terrain was measured."""
    out = np.full((len(places), len(measure.NAMES)), np.nan)
    crops, views, owner, usable = [], [], [], []
    for i, (e, n) in enumerate(places):
        even = 2 * round(e / 2), 2 * round(n / 2)
        square, circle = area.missing(*even, 40)[0], area.missing(*even, 100)[1]
        if np.isfinite(area.window(*even, 80)).mean() < 0.3 or square == 1:
            continue
        window, crop = area.flat_filled(*even, 80), search.level(area.window2(e, n, 73))
        out[i, 2:] = measure.measure(window, crop, (square, circle), model)
        pictures = measure.stamps(window)
        views += pictures
        owner += [i] * len(pictures)
        crops.append(crop[10:136, 10:136])
        usable.append(i)
        report((i + 1) / len(places))
    if usable:
        out[usable, 0] = model.search_score(np.stack(crops), version)
        best = np.zeros(len(places))
        if views:
            np.maximum.at(best, owner, model.shape_score(np.stack(views)))
        p = np.clip(best[usable], 0.001, 0.999)
        out[usable, 1] = np.log(p / (1 - p))
    return out
