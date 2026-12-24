"""What the record of a site needs besides height and width: altitude, base, volume, commune, registered sites near it."""
import collections
import functools
import json
import math
import os
import urllib.parse
import urllib.request

import numpy as np

from .relief import box_mean, fill

COMMUNES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "communes.npz")
REGISTER = "https://eism.geo-spatial.ro/eismgeo/rest/services/Patrimoniu/PatrimoniuWM/MapServer"
NEAR = 250      # m: a registered site this close to a place is named with it


# ── size ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def size(z, cell):
    """Altitude of the top (m), diameter of the base (m) and volume (m3) of the place in the middle of a square of terrain.

    The ground is the plane through the ring 45-70 m away. The base ends where the steepest part of the mean slope around the
    top, continued, reaches the ground. Base and volume are None where that is more than 60 m from the top.
    """
    if np.isnan(z).mean() > 0.02:
        return dict(altitude=None, base=None, volume=None)
    n = len(z)
    y, x = (np.mgrid[:n, :n] + 0.5 - n / 2) * cell
    far, z = np.hypot(y, x), fill(z).astype(np.float64)
    ring = (far >= 45) & (far <= 70)
    fit = np.linalg.lstsq(np.c_[x[ring], y[ring], np.ones(ring.sum())], z[ring], rcond=None)[0]
    up = z - (fit[0] * x + fit[1] * y + fit[2])
    top = np.unravel_index(np.where(far <= 12, box_mean(up, max(1, round(2 / cell))), -np.inf).argmax(), z.shape)
    around = np.hypot(y - y[top], x - x[top])
    steps = np.minimum((around / 2).astype(int), 30).ravel()            # rings of 2 m
    mean = np.convolve(np.bincount(steps, up.ravel()) / np.maximum(np.bincount(steps), 1), np.ones(3) / 3, "valid")[:28]
    steep = -np.gradient(mean, 2)[:18]
    k = int(steep.argmax())
    reach = 2 * k + 3 + mean[k] / steep[k] if steep[k] > 0 and mean[k] > 0 else 99
    out = dict(altitude=round(float(box_mean(z, max(1, round(1 / cell)))[top]), 1), base=None, volume=None)
    if reach <= 60:
        out.update(base=round(2 * reach), volume=max(0, round(float(up[around <= reach].sum()) * cell ** 2)))
    return out


# ── communes ─────────────────────────────────────────────────────────────────────────────────────────────────────────
class Commune(collections.namedtuple("Commune", "siruta name county rings")):
    title = property(lambda self: f"{self.name}, {self.county}")


@functools.lru_cache(1)
def _communes():
    """Borders of all communes and towns of Romania in Stereo 70, simplified to some tens of metres.
    Source: ANCPI, administrative units, 7 March 2024 (CC BY 4.0)."""
    with np.load(COMMUNES) as d:
        steps, ends = np.c_[d["steps_e"], d["steps_n"]].astype(np.int64), np.cumsum(d["points"] - 1)
        rings = [10.0 * np.vstack([f, f + part.cumsum(0)]) for f, part in zip(d["first"].astype(np.int64), np.split(steps, ends[:-1]))]
        return dict(rings=rings, owner=d["owner"].astype(int), low=np.array([r.min(0) for r in rings]), high=np.array([r.max(0) for r in rings]),
                    siruta=d["siruta"], name=bytes(d["name"]).decode().split("\n"), county=bytes(d["county"]).decode().split("\n"))


def commune_at(e, n):
    """The commune or town a point (Stereo 70) belongs to; None outside Romania."""
    c = _communes()
    near = np.flatnonzero((c["low"] <= (e, n)).all(1) & (c["high"] >= (e, n)).all(1))
    inside = collections.Counter(c["owner"][i] for i in near if within(c["rings"][i], e, n))
    return next((_commune(k) for k, times in inside.items() if times % 2), None)


def commune(siruta):
    return next((_commune(k) for k in np.flatnonzero(_communes()["siruta"] == int(siruta))), None)


def _commune(k):
    c = _communes()
    return Commune(int(c["siruta"][k]), c["name"][k], c["county"][k], [c["rings"][i] for i in np.flatnonzero(c["owner"] == k)])


def within(ring, e, n):
    """Is the point inside this closed line?"""
    a, b = ring, np.roll(ring, -1, 0)
    cross = (a[:, 1] > n) != (b[:, 1] > n)
    a, b = a[cross], b[cross]
    return bool(np.count_nonzero(e < a[:, 0] + (n - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])) % 2)


def inside(rings, e, n):
    return sum(within(r, e, n) for r in rings) % 2 == 1


def part_in(rings, west, south, east, north):
    """Smallest rectangle of even metres around the part of a commune that lies in the given one; None if there is none."""
    found = []
    for p in rings:
        for axis, limit, sign in ((0, west, 1), (0, east, -1), (1, south, 1), (1, north, -1)):
            if not len(p):
                break
            q = np.roll(p, -1, 0)
            a, b = sign * (p[:, axis] - limit), sign * (q[:, axis] - limit)
            cut = (a >= 0) != (b >= 0)
            share = np.where(cut, a / np.where(cut, a - b, 1), 0)[:, None]
            keep = np.empty((2 * len(p), 2))
            keep[::2], keep[1::2] = p, p + share * (q - p)
            use = np.empty(2 * len(p), bool)
            use[::2], use[1::2] = a >= 0, cut
            p = keep[use]
        if len(p):
            found.append(p)
    if not found:
        return None
    (w, s), (e, n) = np.vstack(found).min(0), np.vstack(found).max(0)
    box = max(west, 2 * math.floor(w / 2)), max(south, 2 * math.floor(s / 2)), min(east, 2 * math.ceil(e / 2)), min(north, 2 * math.ceil(n / 2))
    return box if box[0] < box[2] and box[1] < box[3] else None


# ── registered sites ─────────────────────────────────────────────────────────────────────────────────────────────────
class RegisterError(RuntimeError):
    """The register did not answer."""


def register(west, south, east, north):
    """Sites of the National Archaeological Record of Romania (RAN) in a rectangle of Stereo 70, asked from the map of the
    National Institute of Heritage: [{code, name, e, n, known, rings}].

    known   False where the record has no position of its own and the map shows the middle of the village instead
    rings   borders of the site, where they were drawn
    The map also marks mounds that have no record: these have neither code nor name.
    """
    box = f"{west},{south},{east},{north}"
    sites = {}
    for f in _ask(0, box, "CODSIT,NUMESIT,COORD"):
        a, at = f["attributes"], f["geometry"]
        sites[_clean(a["CODSIT"]) or len(sites)] = dict(code=_clean(a["CODSIT"]), name=_clean(a["NUMESIT"]), e=round(at["x"]), n=round(at["y"]), known=a["COORD"] == "DA", rings=[])
    for f in _ask(6, box, "CodRAN,Nume,Toponim"):
        a, rings = f["attributes"], [[[round(x), round(y)] for x, y in r] for r in f["geometry"]["rings"]]
        code, (e, n) = _clean(a["CodRAN"]), np.mean(max(rings, key=len), 0)
        site = sites.setdefault(code or len(sites), dict(code=code, name=_clean(a["Toponim"]), rings=[]))
        site.update(known=True, e=round(e), n=round(n), name=_clean(a["Nume"]) or site["name"])
        site["rings"] += rings
    marked = [(round(f["geometry"]["x"]), round(f["geometry"]["y"])) for f in _ask(5, box, "")]
    known = [s for s in sites.values() if s["known"]]
    return sorted(sites.values(), key=lambda s: (s["code"], s["name"])) + [
        dict(code="", name="", e=e, n=n, known=True, rings=[]) for e, n in marked if all(away(s, e, n) > 50 for s in known)]


def _clean(text):
    return " ".join((text or "").replace("ş", "ș").replace("ţ", "ț").replace("Ş", "Ș").replace("Ţ", "Ț").split())


def _ask(layer, box, fields):
    out, key = [], "OBJECTID_1" if layer == 5 else "OBJECTID"
    while True:
        query = urllib.parse.urlencode({"where": "1=1", "geometry": box, "geometryType": "esriGeometryEnvelope", "inSR": 3844, "outSR": 3844,
                                        "outFields": f"{key},{fields}".strip(","), "orderByFields": key, "resultOffset": len(out), "f": "json"})
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{REGISTER}/{layer}/query?{query}", headers={"User-Agent": "mound-scanner"}), timeout=20) as r:
                answer = json.load(r)
        except (OSError, ValueError) as e:
            raise RegisterError(f"{type(e).__name__}: {e}") from e
        if "features" not in answer:
            raise RegisterError(str(answer.get("error", answer))[:200])
        out += answer["features"]
        if not answer.get("exceededTransferLimit") or not answer["features"]:
            return out


def away(site, e, n):
    """Metres from a point to a registered site: 0 inside its borders."""
    if not site["rings"]:
        return math.hypot(site["e"] - e, site["n"] - n)
    rings = [np.array(r, float) for r in site["rings"]]
    if inside(rings, e, n):
        return 0.0
    best = math.inf
    for a in rings:
        side = np.roll(a, -1, 0) - a
        t = np.clip((((e, n) - a) * side).sum(1) / np.maximum((side ** 2).sum(1), 1e-9), 0, 1)
        best = min(best, float(np.hypot(*(a + t[:, None] * side - (e, n)).T).min()))
    return best


def nearest(sites, e, n):
    """The registered site closest to a place, with a known position and at most NEAR metres away, and its distance."""
    found = [(away(s, e, n), i) for i, s in enumerate(sites) if s["known"] and any(
        min(x for x, _ in r) - NEAR <= e <= max(x for x, _ in r) + NEAR and min(y for _, y in r) - NEAR <= n <= max(y for _, y in r) + NEAR
        for r in s["rings"] or [[(s["e"], s["n"])]])]
    d, i = min(found, default=(math.inf, 0))
    return None if d > NEAR else dict(code=sites[i]["code"], name=sites[i]["name"], distance=round(d))
