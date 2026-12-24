"""A scan from request to result: works piece by piece, keeps every finished piece on disk and continues from there."""
import json
import os
import threading
import time

import numpy as np

from . import engine, pictures

ORDER = {"probable": 0, "look": 1, "hillside": 2}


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
        self._spent, self._worked = 0.0, 0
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
        try:
            for piece in self.pieces:
                old = self.results.get(piece)
                if old and not any(s[2] == "failed" for s in old["squares"]):
                    continue
                if self._stop.is_set():
                    self.state = "stopped"
                    return False
                start = time.time()
                result = self._scan(piece)
                with self._lock:
                    self.results[piece] = result
                self._spent, self._worked = self._spent + time.time() - start, self._worked + 1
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

    def _report(self, step, share):
        self.step, self.share = step, share

    def _scan(self, piece):
        self._report("terrain", 0)
        area, squares = engine.read(piece, self.tiles, self._report)
        places = engine.find(area, piece, self.model, self._report)
        for p in places:
            lon, lat = pictures.to_wgs.transform(p["e"], p["n"])
            p.update(lat=round(lat, 6), lon=round(lon, 6), profile=pictures.profiles(area, p["e"], p["n"]),
                     picture=pictures.data_uri(pictures.close_view(area, p["e"], p["n"])))
        result = {"places": places, "squares": squares, "relief": None}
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
        """How far the scan is: 0-1, the current step and the seconds left (None until the first piece is done)."""
        done, total = len(self.results), len(self.pieces)
        now = {"terrain": 0.0, "search": 0.35, "measure": 0.85}[self.step] + self.share * {"terrain": 0.35, "search": 0.5, "measure": 0.15}[self.step]
        share = 1.0 if self.state == "done" else min(1.0, (done + (now if self.state == "running" else 0)) / total)
        left = self._spent / self._worked * max(0, total - done - now) if self._worked and self.state == "running" else None
        return {"state": self.state, "step": self.step, "share": round(share, 3), "left": left and round(left), "error": self.error,
                "pieces": [done, total]}

    def reliefs(self):
        """Relief pictures ready so far: [name, bounds]."""
        with self._lock:
            return [["_".join(map(str, p)), r["relief"]] for p, r in self.results.items() if r["relief"]]

    def relief(self, name):
        with open(os.path.join(self.folder, "pieces", os.path.basename(name) + ".webp"), "rb") as f:
            return f.read()


def _write(path, content):
    """Write a whole file or nothing."""
    part = path + ".part"
    with open(part, "wb") as f:
        f.write(content if isinstance(content, bytes) else content.encode())
    os.replace(part, path)
