"""A scan from request to result: works piece by piece, keeps every finished piece on disk and continues from there."""
import json
import os
import threading
import time

import numpy as np

from . import engine, pictures
from .relief import MARGIN

ORDER = {"probable": 0, "look": 1, "hillside": 2}
STEPS = {"terrain": 0.35, "search": 0.5, "measure": 0.15}       # steps of the work on a piece and their share of the bar


def box_around(lat, lon, km):
    """Square of `km` km centred on a point, in Stereo 70 (even metres)."""
    e, n = pictures.from_wgs.transform(lon, lat)
    if not (np.isfinite(e) and np.isfinite(n)):
        raise ValueError(f"not a position: {lat}, {lon}")
    half = round(km * 250) * 2
    e, n = 2 * round(e / 2), 2 * round(n / 2)
    return e - half, n - half, e + half, n + half


class Scan:
    """One rectangle (west, south, east, north; whole even metres, Stereo 70), scanned into a folder."""

    def __init__(self, box, folder, tiles, model):
        self.box = tuple(int(v) for v in box)
        if any(v % 2 for v in self.box) or self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError(f"not a rectangle in even metres: {self.box}")
        self.folder, self.tiles, self.model = folder, tiles, model
        self.pieces = engine.pieces(*self.box)
        self.metres = 1.5 if self.box[2] - self.box[0] <= 3000 else 2.5      # detail of the relief on the map
        self.results = {}
        self.step, self.share, self.state, self.error = "terrain", 0.0, "waiting", None
        self._stop, self._lock = threading.Event(), threading.Lock()
        self._piece, self._fresh, self._clock = None, set(), 0.0      # piece being scanned; pieces finished in this run
        self._pace = {step: [0.0, 0.0] for step in STEPS}             # seconds spent in each step, km2 they covered
        os.makedirs(os.path.join(folder, "pieces"), exist_ok=True)
        request, path = {"box": list(self.box), "model": model.version}, os.path.join(folder, "scan.json")
        if os.path.exists(path):
            with open(path) as f:
                if json.load(f) != request:
                    raise ValueError(f"{folder} holds a different scan; choose another folder")
        else:
            _write(path, json.dumps(request))
        for piece in self.pieces:
            if os.path.exists(self._path(piece)):
                with open(self._path(piece)) as f:
                    self.results[piece] = json.load(f)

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

    def start(self):
        """Run in the background."""
        self._stop.clear()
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
        return piece in self._fresh or old is not None and "blocks" in old and not any(s[2] == "failed" for s in old["squares"])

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
        for p in places:
            lon, lat = pictures.to_wgs.transform(p["e"], p["n"])
            p.update(lat=round(lat, 6), lon=round(lon, 6), profile=pictures.profiles(area, p["e"], p["n"]),
                     picture=pictures.data_uri(pictures.close_view(area, p["e"], p["n"])))
        result = {"places": places, "blocks": [pictures.block(area, p["e"], p["n"]) for p in places], "squares": squares, "relief": None}
        if any(share for _, _, _, share, _ in squares):
            image, bounds = pictures.overlay(area, piece, self.metres)
            _write(self._path(piece, "webp"), image)
            result["relief"] = bounds
        _write(self._path(piece), json.dumps(result))
        return result

    # ── what is known so far ─────────────────────────────────────────────────────────────────────────────────────
    def places(self):
        """Places found so far, numbered: probable mounds first, then those worth a second look, hillsides last."""
        with self._lock:
            found = [p for piece in self.pieces if piece in self.results for p in self.results[piece]["places"]]
        if not found:
            return []
        best = engine.distinct(np.array([(p["e"], p["n"]) for p in found], float), np.array([p["score"] for p in found]))
        out = sorted((found[i] for i in best), key=lambda p: (ORDER[p["kind"]], -p["score"]))
        return [dict(p, id=i) for i, p in enumerate(out, 1)]

    def block(self, e, n):
        """The ground around one place, for the view in 3D. None in a piece scanned before there was such a view."""
        with self._lock:
            results = list(self.results.values())
        return next((b for r in results for p, b in zip(r["places"], r.get("blocks", ())) if (p["e"], p["n"]) == (e, n)), None)

    def ground(self):
        """km2 asked for, scanned, without terrain data and not downloaded, plus the squares that were not scanned."""
        with self._lock:
            squares = [s for r in self.results.values() for s in r["squares"]]
        km = {"asked": (self.box[2] - self.box[0]) * (self.box[3] - self.box[1]) / 1e6, "scanned": 0.0, "nodata": 0.0, "failed": 0.0}
        missing = []
        for n, e, state, share, size in squares:
            if state == "failed":
                km["failed"] += size
            else:
                km["scanned"] += share * size
                km["nodata"] += (1 - share) * size
            if share < 0.02:
                w, s, a, b = self.box
                corners = max(w, e * 1000), max(s, n * 1000), min(a, e * 1000 + 1000), min(b, n * 1000 + 1000)
                missing.append({"state": state, "outline": pictures.outline(*corners)})
        return {**{k: round(v, 2) for k, v in km.items()}, "missing": missing}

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
