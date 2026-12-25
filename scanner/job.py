"""A scan from request to result: works piece by piece, keeps every finished piece on disk and continues from there."""
import functools
import json
import os
import threading
import time

import numpy as np

from . import engine, geotiff, own, pictures, record, shaded
from .relief import MARGIN

ORDER = {"probable": 0, "look": 1, "hillside": 2}
CONTENT = 4         # what a finished piece holds; pieces kept from an earlier version of the scanner are scanned again
STEPS = {"terrain": 0.35, "search": 0.5, "measure": 0.15}       # steps of the work on a piece and their share of the bar


def box_around(lat, lon, km):
    """Square of `km` km centred on a point, in Stereo 70 (even metres)."""
    e, n = pictures.from_wgs.transform(lon, lat)
    if not (np.isfinite(e) and np.isfinite(n)):
        raise ValueError(f"not a position: {lat}, {lon}")
    half = round(km * 250) * 2
    e, n = 2 * round(e / 2), 2 * round(n / 2)
    return e - half, n - half, e + half, n + half


def box_of(commune):
    """Rectangle of even metres around a commune."""
    (w, s), (e, n) = np.vstack(commune.rings).min(0), np.vstack(commune.rings).max(0)
    return 2 * int(w // 2), 2 * int(s // 2), 2 * int(-(-e // 2)), 2 * int(-(-n // 2))


def pieces(box, commune=None):
    """The pieces a rectangle is scanned in; of a commune, only what holds a part of it."""
    whole = engine.pieces(*box)
    return [part for part in (record.part_in(commune.rings, *p) for p in whole) if part] if commune else whole


def outline(box, commune=None):
    """Borders of the scanned ground, for the map: rings of [lat, lon]."""
    return pictures.rings(commune.rings) if commune else [pictures.outline(*box)]


def in_romania(box):
    w, s, e, n = box
    return any(record.commune_at(x, y) for x in np.linspace(w, e, 5) for y in np.linspace(s, n, 5))


class Scan:
    """One rectangle (west, south, east, north; whole even metres, Stereo 70), a commune inside it or a terrain model of the user's
    own (`mine`: its own.json, with its id), scanned into a folder."""

    def __init__(self, box, folder, tiles, model, commune=None, name="", mine=None):
        self.box = tuple(int(v) for v in box)
        if any(v % 2 for v in self.box) or self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError(f"not a rectangle in even metres: {self.box}")
        self.folder, self.tiles, self.model = folder, tiles, model
        self.pieces, self.commune, self.mine = pieces(self.box, commune), commune, mine
        self._theirs = mine and own.coordinates(mine)                # Stereo 70 -> the system of the user's files
        self.metres = 1.5 if self.box[2] - self.box[0] <= 3000 else 2.5      # detail of the relief on the map
        self.results = {}
        self.step, self.share, self.state, self.error = "terrain", 0.0, "waiting", None
        self._stop, self._lock, self.thread = threading.Event(), threading.Lock(), None
        self._piece, self._fresh, self._clock = None, set(), 0.0      # piece being scanned; pieces finished in this run
        self._pace = {step: [0.0, 0.0] for step in STEPS}             # seconds spent in each step, km2 they covered
        os.makedirs(os.path.join(folder, "pieces"), exist_ok=True)
        request, path = {"box": list(self.box), "model": model.version}, os.path.join(folder, "scan.json")
        if commune:
            request["commune"] = commune.siruta
        if mine:
            request["own"] = mine["id"]
        if os.path.exists(path):
            with open(path) as f:
                if json.load(f) != request:
                    raise ValueError(f"{folder} holds a different scan; choose another folder")
        else:
            _write(path, json.dumps(request))
        for piece in self.pieces:
            if os.path.exists(self._path(piece)):
                with open(self._path(piece)) as f:
                    result = json.load(f)
                if result.get("content") == CONTENT:
                    self.results[piece] = result
        self.name, self.sites = kept(folder, "name.json") or "", kept(folder, "register.json")      # registered sites, once asked
        if name and name != self.name:
            self.name = name
            self._keep("name.json", name)

    def _keep(self, name, content):
        _write(os.path.join(self.folder, name), json.dumps(content, ensure_ascii=False))

    def _path(self, piece, ext="json"):
        return os.path.join(self.folder, "pieces", "_".join(map(str, piece)) + "." + ext)

    def run(self):
        """Scan what is not finished yet. Returns True when everything is done, False when stopped."""
        self.state, self.error = "running", None
        self._piece, self._fresh = None, set()
        try:
            for piece in self.pieces:
                if self._finished(piece):
                    continue
                if self._stop.is_set():
                    self.state = "stopped"
                    return False
                with self._lock:
                    self._piece, self.step, self.share, self._clock = piece, "terrain", 0.0, time.time()
                result = self._scan(piece)
                self._report("measure", 1)
                with self._lock:
                    self.results[piece], self._piece = result, None
                    self._fresh.add(piece)
            self.state = "done"
            return True
        except Exception as e:
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            raise

    def settle(self):
        """The state of a scan taken from its folder."""
        self.state = "done" if all(self._finished(p) for p in self.pieces) else "stopped"

    def start(self):
        """Run in the background."""
        self._stop.clear()
        if self.thread and self.thread.is_alive():
            return
        self.state = "running"
        self.thread = threading.Thread(target=self._quiet, daemon=True)
        self.thread.start()

    def _quiet(self):
        try:
            self.run()
        except Exception:
            import traceback
            traceback.print_exc()

    def stop(self):
        self._stop.set()

    def _finished(self, piece):
        """Nothing left to do for this piece in this run; squares that could not be fetched are tried again once per run."""
        old = self.results.get(piece)
        return piece in self._fresh or old is not None and not any(s[2] == "failed" for s in old["squares"])

    def _report(self, step, share):
        """Called along the way: `share` of this step is done. The time since the last call went into the step before."""
        now = time.time()
        with self._lock:
            pace = self._pace[self.step]
            pace[0] += now - self._clock
            pace[1] += ((share if step == self.step else 1) - self.share) * _terrain(self._piece)
            self.step, self.share, self._clock = step, share, now

    def _scan(self, piece):
        area, squares = engine.read(piece, self.tiles, self._report)
        places = engine.find(area, piece, self.model, self._report)
        ground = self.tiles.fine([(p["e"], p["n"]) for p in places], pictures.BLOCK)
        for i, p in enumerate(places):
            e, n = p["e"], p["n"]
            lon, lat = pictures.to_wgs.transform(e, n)
            p["lidar"] = None if self.mine else engine.lidar(area, e - 20, n - 20, e + 20, n + 20)
            if p["lidar"] not in (None, shaded.HEIGHTS):
                ground[i] = area.window(e, n, pictures.BLOCK, 1), 1.0, e, n
            p.update(lat=round(lat, 6), lon=round(lon, 6), profile=pictures.profiles(area, e, n),
                     picture=pictures.data_uri(pictures.close_view(area, e, n)), **record.size(*ground[i][:2]))
            if p["altitude"] is not None and p["lidar"] not in (None, shaded.HEIGHTS):
                p["altitude"] = round(p["altitude"])
        blocks = [pictures.block(*g) for g in ground]
        result = {"places": places, "blocks": blocks, "squares": squares, "relief": None, "content": CONTENT}
        if any(s[3] for s in squares):
            image, result["relief"] = pictures.overlay(area, piece, self.metres)
            _write(self._path(piece, "webp"), image)
        _write(self._path(piece), json.dumps(result))
        return result

    # ── what is known so far ─────────────────────────────────────────────────────────────────────────────────────
    def places(self):
        """Places found so far, numbered: probable mounds first, then those worth a second look, at the end those on hillsides.
        Each with its commune and the registered site at it or near it."""
        with self._lock:
            found = [p for piece in self.pieces if piece in self.results for p in self.results[piece]["places"]]
        if self.commune:
            found = [p for p in found if record.inside(self.commune.rings, p["e"], p["n"])]
        out = []
        if found:
            best = engine.distinct(np.array([(p["e"], p["n"]) for p in found], float), np.array([p["score"] for p in found]))
            out = sorted((found[i] for i in best), key=lambda p: (ORDER[p["kind"]], -p["score"]))
        return [self._known(p, i) for i, p in enumerate(out, 1)]

    def _known(self, p, i):
        where, site = record.commune_at(p["e"], p["n"]), self.sites and record.nearest(self.sites["sites"], p["e"], p["n"])
        x, y = self._theirs(p["e"], p["n"]) if self._theirs else (p["e"], p["n"])
        return dict(p, id=i, x=round(x), y=round(y), crs=self.system or "Stereo 70", commune=where and where.name, county=where and where.county, siruta=where and where.siruta, site=site)

    def block(self, e, n):
        """The ground around one place, for the view in 3D."""
        with self._lock:
            results = list(self.results.values())
        return next((b for r in results for p, b in zip(r["places"], r["blocks"]) if (p["e"], p["n"]) == (e, n)), None)

    def ask_register(self):
        """Fetch the registered sites of the scanned ground and a little around it."""
        w, s, e, n = self.box
        sites = {"date": time.strftime("%Y-%m-%d"), "sites": [] if not self.romania else record.register(w - record.NEAR, s - record.NEAR, e + record.NEAR, n + record.NEAR)}
        self._keep("register.json", sites)
        self.sites = sites

    # ── the ground ───────────────────────────────────────────────────────────────────────────────────────────────
    def ground(self):
        """km2 asked for, scanned, without terrain data and not downloaded; the resolution of the terrain model in m, that of the
        largest part first, with its km2; and the squares that were not scanned."""
        with self._lock:
            squares = [(piece, *s) for piece, r in self.results.items() for s in r["squares"]]
        km = {"asked": sum((e - w) * (n - s) for w, s, e, n in self.pieces) / 1e6, "scanned": 0.0, "nodata": 0.0, "failed": 0.0}
        missing, lidar = [], {}
        for (w, s, a, b), n, e, state, share, size, cell in squares:
            lidar[cell] = lidar.get(cell, 0) + share * size
            if state == "failed":
                km["failed"] += size
            else:
                km["scanned"] += share * size
                km["nodata"] += (1 - share) * size
            if share < 0.02:
                corners = max(w, e * 1000), max(s, n * 1000), min(a, e * 1000 + 1000), min(b, n * 1000 + 1000)
                missing.append({"state": state, "outline": pictures.outline(*corners)})
        if self.mine:                                   # around files that are not in Stereo 70 the squares are never full
            km, missing = {**km, "asked": self.mine["km2"], "nodata": 0.0}, []
        parts = [] if self.mine else [[cell, round(v, 2)] for cell, v in sorted(lidar.items(), key=lambda p: -p[1]) if v >= 0.02]
        return {**{k: round(v, 2) for k, v in km.items()}, "lidar": parts, "missing": missing}

    def progress(self):
        """How far the scan is: 0-1, the current step and the seconds left at the pace of this scan (None while unknown)."""
        with self._lock:
            whole, rest = sum(map(_terrain, self.pieces)), sum(_terrain(p) for p in self.pieces if not self._finished(p))
            here, now = _terrain(self._piece) if self._piece else 0, list(STEPS).index(self.step)
            done = {step: here * (1 if i < now else self.share if i == now else 0) for i, step in enumerate(STEPS)}
            share = 1 - (rest - sum(STEPS[step] * done[step] for step in STEPS)) / whole
            left = None
            if self.state == "running" and self._pace["search"][1] > 0.1 * here:
                left = round(sum(seconds / km2 * (rest - done[step]) for step, (seconds, km2) in self._pace.items() if km2))
            return {"state": self.state, "step": self.step, "share": round(share, 3), "left": left, "error": self.error}

    def reliefs(self):
        """Relief pictures ready so far: [name, bounds]."""
        with self._lock:
            return [["_".join(map(str, p)), r["relief"]] for p, r in self.results.items() if r["relief"]]

    def relief(self, name):
        with open(os.path.join(self.folder, "pieces", os.path.basename(name) + ".webp"), "rb") as f:
            return f.read()

    def outline(self):
        return self.mine["outline"] if self.mine else outline(self.box, self.commune)

    @property
    def system(self):
        """Name of the coordinates given besides latitude and longitude: those of the user's files, or Stereo 70."""
        return self.mine["system"] if self._theirs else "Stereo 70" if self.romania else None

    @functools.cached_property
    def romania(self):
        """Does any of it lie in Romania, where communes, registered sites and the old map are known?"""
        return in_romania(self.box)

    def terrain(self, path):
        """The published heights of the scanned ground as a GeoTIFF: in cells of 0.5 m up to 9 km2, of 1 m beyond. Tiles that lie
        here are used."""
        w, s, e, n = self.box
        cell = 0.5 if (e - w) * (n - s) <= 9e6 else 1.0
        per = round(1000 / cell)

        def rows():
            for kn in range((n - 1) // 1000, s // 1000 - 1, -1):
                line = np.full((per, per * ((e - 1) // 1000 - w // 1000 + 1)), np.nan, np.float32)
                for i, ke in enumerate(range(w // 1000, (e - 1) // 1000 + 1)):
                    z = self.tiles.whole(kn, ke, per)
                    if z is not None:
                        line[:, i * per:(i + 1) * per] = z
                top, bottom = max(0, (kn + 1) * 1000 - n), max(0, s - kn * 1000)
                yield line[round(top / cell):per - round(bottom / cell), round(w % 1000 / cell):][:, :round((e - w) / cell)]

        geotiff.write(path, rows(), round((n - s) / cell), round((e - w) / cell), w, n, cell)


def kept(folder, name):
    """What a scan noted in its folder; None if nothing."""
    path = os.path.join(folder, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def _terrain(piece):
    """km2 read for a piece, with the margin around it: the work grows with them."""
    west, south, east, north = piece
    return (east - west + 2 * MARGIN) * (north - south + 2 * MARGIN) / 1e6


def _write(path, content):
    """Write a whole file or nothing."""
    part = path + ".part"
    with open(part, "wb") as f:
        f.write(content if isinstance(content, bytes) else content.encode())
    os.replace(part, path)
