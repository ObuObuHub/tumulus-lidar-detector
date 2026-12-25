"""The page of the scanner and what answers it: a small server on this computer, or a Colab notebook."""
import base64
import collections
import glob
import hashlib
import itertools
import json
import os
import re
import shutil
import threading
import time

import numpy as np

from . import export, job, own, pictures, record, shaded
from .tiles import Tiles

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [1, 2, 3, 5, 10]
OPEN_BY_ITSELF = 400        # km2: up to here a saved page also carries the relief
STANDING = 300              # places: up to here it also carries the views in 3D
PART = 3 << 20              # bytes of a file handed over at a time: a notebook passes little more in one answer
PACE = {"cuda": 4.3, "mps": 2.4, "cpu": 47}      # seconds a km2 takes; "cpu" on the two cores of a free notebook
CALLS = "area locate bring cut earlier reopen scan again look stop relief block register file".split()


def page(setup):
    with open(os.path.join(HERE, "page.html"), encoding="utf-8") as f:
        html = f.read()
    with open(os.path.join(HERE, "ground.js"), encoding="utf-8") as f:
        html = html.replace("/*GROUND*/", f.read())
    return html.replace("/*SETUP*/", json.dumps(setup, ensure_ascii=False).replace("</", "<\\/"))


def heading(id, scan):
    """What the page writes over a scan, and the borders it draws."""
    west, south, east, north = scan.box
    return {"id": id, "name": scan.name, "km": None if scan.commune or scan.mine else (east - west) / 1000, "km2": scan.mine["km2"] if scan.mine else _km2(scan.pieces),
            "outline": scan.outline(), "own": bool(scan.mine), "romania": scan.romania, "system": scan.system}


def _km2(pieces):
    return round(sum((e - w) * (n - s) for w, s, e, n in pieces) / 1e6, 1)


def saved_page(id, scan, text=None):
    """The result as one HTML file, which opens anywhere without the scanner."""
    ground, relief, places = scan.ground(), [], scan.places()
    if len(places) <= STANDING:
        places = [dict(p, block=scan.block(p["e"], p["n"])) for p in places]
    if ground["asked"] <= OPEN_BY_ITSELF:
        relief = [[name, bounds, pictures.data_uri(scan.relief(name), "webp")] for name, bounds in scan.reliefs()]
    return page({"mode": "file", "text": text or {}, "scan": heading(id, scan), "when": time.time(), "result": {
        "progress": {"state": "stopped" if scan.state == "stopped" else "done"}, "news": "1", "places": places, "ground": ground, "reliefs": relief}})


class App:
    """Answers the page. One scan runs at a time."""

    def __init__(self, tiles, model, folder, text=None):
        self.tiles, self.model, self.text = tiles, model, text or {}
        self.folder = os.path.expanduser(folder)
        self.scans, self.sent, self.asking, self.cutting = {}, {}, {}, {}
        self._lock = threading.Lock()
        for f in glob.glob(os.path.join(self.folder, "terrain", "new_*")):       # handed over in part, then left
            shutil.rmtree(f, ignore_errors=True)

    def setup(self, mode):
        return {"mode": mode, "text": self.text, "zones": shaded.zones(), "sizes": SIZES, "slow": self.model.device == "cpu"}

    def answer(self, name, args):
        if name not in CALLS:
            raise KeyError(name)
        with self._lock:
            return getattr(self, name)(**args)

    # ── choosing ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _asked(self, lat, lon, km):
        """The ground asked for: (id, rectangle, commune, name of the place); None where there is no terrain."""
        lat, lon = float(lat), float(lon)
        here = record.commune_at(*pictures.from_wgs.transform(lon, lat))
        if km == "commune":
            if not here:
                return None
            id, box = f"c{here.siruta}", job.box_of(here)
        else:
            box = job.box_around(lat, lon, min(float(km), max(SIZES)))
            id = "_".join(map(str, box))
        west, south, east, north = box
        if not (self.tiles.pictures and job.in_romania(box)) and not any(
                self.tiles.exists(n, e) for n in range(south // 1000, (north - 1) // 1000 + 1) for e in range(west // 1000, (east - 1) // 1000 + 1)):
            return None
        return id, box, here if km == "commune" else None, here.title if here else ""

    def _lidar(self, box, commune):
        """Resolution of the terrain model in a rectangle or a commune, that of the largest part first."""
        west, south, east, north = box
        seen = collections.Counter()
        for e, n in itertools.product(np.linspace(west, east, 9)[1:-1], np.linspace(south, north, 9)[1:-1]):
            if not commune or record.inside(commune.rings, e, n):
                lon, lat = pictures.to_wgs.transform(e, n)
                square = int(n // 1000), int(e // 1000)
                seen[shaded.HEIGHTS if self.tiles.exists(*square) and not shaded.bare(*square) else shaded.zone(lat, lon)] += 1
        return [cell for cell, _ in seen.most_common() if cell]

    def area(self, lat, lon, km):
        """What a scan here would cover, and how long it would take."""
        asked = self._asked(lat, lon, km)
        if not asked:
            return {"error": "outside"}
        _, box, commune, name = asked
        km2 = _km2(job.pieces(box, commune))
        return {"name": name, "km2": km2, "minutes": km2 * PACE[self.model.device] / 60, "outline": job.outline(box, commune), "lidar": self._lidar(box, commune)}

    def locate(self, east, north):
        """Stereo 70 -> latitude, longitude. Surveyors write the north first, so when only one order falls in Romania it is taken."""
        orders = [(float(east), float(north)), (float(north), float(east))]
        e, n = next(((e, n) for e, n in orders if record.commune_at(e, n)), orders[0])
        lon, lat = pictures.to_wgs.transform(e, n)
        return {"lat": lat, "lon": lon}

    # ── a terrain model of the user's own ────────────────────────────────────────────────────────────────────────
    def _terrain(self, id):
        if not re.fullmatch(r"\w+", id):
            raise ValueError(f"not a terrain model: {id}")
        return os.path.join(self.folder, "terrain", id)

    def _mine(self, id):
        about = job.kept(self._terrain(id), "own.json")
        return about and {"id": id, **about}

    def bring(self, key, name, at, data):
        """A part of a file, handed over by the page."""
        folder = self._terrain("new_" + key)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, os.path.basename(name)), "r+b" if at else "wb") as f:
            f.seek(at)
            f.write(base64.b64decode(data))
        return {}

    def cut(self, key):
        """Makes tiles of the files brought, in the background; answers with what there is to scan, or why it cannot be."""
        if key not in self.cutting:
            state = self.cutting[key] = {"wait": True, "share": 0.0}
            threading.Thread(target=self._cut, args=(self._terrain("new_" + key), state), daemon=True).start()
        state = self.cutting[key]
        return dict(state) if state["wait"] else self.cutting.pop(key)["answer"]

    def _cut(self, folder, state):
        try:
            paths = sorted(f.path for f in os.scandir(folder))
            sums = [hashlib.sha1() for _ in paths]
            for path, h in zip(paths, sums):
                with open(path, "rb") as f:
                    while part := f.read(1 << 20):
                        h.update(part)
            id = "own_" + hashlib.sha1("".join(h.hexdigest() for h in sums).encode()).hexdigest()[:12]      # the same files are the same terrain
            about = own.cut(paths, self._terrain(id), lambda share: state.update(share=round(share, 3)))
            answer = {"id": id, "name": about["name"], "km2": about["km2"], "minutes": about["km2"] * PACE[self.model.device] / 60, "outline": about["outline"], "guessed": about["guessed"], "cell": about["cell"], "romania": job.in_romania(about["box"])}
        except own.TerrainError as e:
            answer = {"error": str(e), "problem": e.problem, "about": e.about}
        except Exception as e:
            import traceback
            traceback.print_exc()
            answer = {"error": f"{type(e).__name__}: {e}"}
        shutil.rmtree(folder, ignore_errors=True)       # the tiles are enough
        state.update(answer=answer, wait=False)

    # ── scanning ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _open(self, id, box, commune, name="", mine=None):
        if id not in self.scans:
            tiles = Tiles([self._terrain(mine["id"])], download=False) if mine else self.tiles
            self.scans[id] = job.Scan(box, os.path.join(self.folder, f"{id}_model{self.model.version}"), tiles, self.model, commune, name, mine)
        self.sent[id] = set()
        return self.scans[id]

    def scan(self, lat=0, lon=0, km=0, name="", own=None):
        mine = own and self._mine(own)
        asked = (own, mine["box"], None, mine["name"]) if mine else self._asked(lat, lon, km)
        if not asked:
            return {"error": "outside"}
        id, box, commune, here = asked
        for other in self.scans.values():
            other.stop()
        scan = self._open(id, box, commune, here if commune or mine else name or here, mine)
        scan.start()
        return heading(id, scan)

    def earlier(self):
        """Scans made before with this model, the latest first."""
        ending, out = f"_model{self.model.version}", []
        for f in os.scandir(self.folder) if os.path.isdir(self.folder) else ():
            path = os.path.join(f.path, "scan.json")
            if f.name.endswith(ending) and os.path.exists(path):
                with open(path) as file:
                    request = json.load(file)
                west, south, east, north = request["box"]
                name = job.kept(f.path, "name.json")
                here = None if name else record.commune_at((west + east) / 2, (south + north) / 2)
                whole = record.commune(request["commune"]) if "commune" in request else None
                mine = self._mine(request["own"]) if "own" in request else None
                if "own" in request and not mine:
                    continue            # its terrain is no longer there
                out.append({"id": f.name.removesuffix(ending), "name": name or here and here.title or "", "km": None if whole or mine else (east - west) / 1000,
                            "km2": mine and mine["km2"], "own": bool(mine), "outline": mine["outline"] if mine else job.outline(request["box"], whole), "when": os.path.getmtime(path)})
        return sorted(out, key=lambda s: -s["when"])[:30]

    def reopen(self, id):
        """A scan made before, as it was left."""
        if not re.fullmatch(r"[\w-]+", id):
            raise ValueError(f"not a scan: {id}")
        for other in self.scans.values():
            other.stop()
        if id not in self.scans:
            with open(os.path.join(self.folder, f"{id}_model{self.model.version}", "scan.json")) as f:
                request = json.load(f)
            here = record.commune_at(sum(request["box"][::2]) / 2, sum(request["box"][1::2]) / 2)
            mine = self._mine(request["own"]) if "own" in request else None
            self._open(id, request["box"], record.commune(request["commune"]) if "commune" in request else None, mine["name"] if mine else here.title if here else "", mine).settle()
        self.sent[id] = set()
        return heading(id, self.scans[id])

    def again(self, id):
        self.scans[id].start()
        return heading(id, self.scans[id])

    def stop(self, id):
        self.scans[id].stop()
        return {}

    def look(self, id, seen=""):
        """Progress and, when a piece was finished since `seen`, everything found so far."""
        scan = self.scans[id]
        progress = scan.progress()
        news = f"{len(scan.results)}-{progress['state']}"
        if news == seen or not scan.results:
            return {"progress": progress, "news": ""}
        if not seen:
            self.sent[id] = set()
        reliefs = [r for r in scan.reliefs() if r[0] not in self.sent[id]]
        self.sent[id].update(name for name, _ in reliefs)
        return {"progress": progress, "news": news, "places": scan.places(), "ground": scan.ground(), "reliefs": reliefs, "asked": scan.sites is not None}

    def relief(self, id, name):
        return {"data": pictures.data_uri(self.scans[id].relief(name), "webp")}

    # ── one place ────────────────────────────────────────────────────────────────────────────────────────────────
    def block(self, id, e, n):
        return self.scans[id].block(e, n)

    def register(self, id):
        """Registered sites around, once the register has answered; asked in the background, so nothing waits for it."""
        scan, thread = self.scans[id], self.asking.get(id)
        if scan.sites is None and not thread:
            thread = self.asking[id] = threading.Thread(target=self._ask, args=(scan,), daemon=True)
            thread.start()
        if thread and thread.is_alive():
            return {"wait": True}
        self.asking.pop(id, None)
        if scan.sites is None:
            return {"error": "silent"}
        return {"near": {p["id"]: p["site"] for p in scan.places()}}

    @staticmethod
    def _ask(scan):
        try:
            scan.ask_register()
        except record.RegisterError as e:
            print(f"the register of archaeological sites did not answer: {e}")

    # ── files ────────────────────────────────────────────────────────────────────────────────────────────────────
    def file(self, id, kind, start=0):
        """One of the files to download, in parts; the first part writes it."""
        scan = self.scans[id]
        path = os.path.join(scan.folder, "terrain.tif" if kind == "tif" else f"mounds.{kind}")
        if not start:
            if kind == "tif":
                scan.terrain(path)
            elif kind == "html":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(saved_page(id, scan, self.text))
            else:
                export.write(scan.places(), kind, path)
        with open(path, "rb") as f:
            f.seek(start)
            return {"data": base64.b64encode(f.read(PART)).decode(), "size": os.path.getsize(path), "next": start + PART}


def serve(app, port=8765, show=True):
    """Run the page on this computer only."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    home = page(app.setup("server")).encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, kind, body):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.send(200, "text/html; charset=utf-8", home)
            found = re.fullmatch(r"/relief/([\w-]+)/([\d_-]+)\.webp", path)
            if found and found[1] in app.scans:
                return self.send(200, "image/webp", app.scans[found[1]].relief(found[2]))
            self.send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.headers.get("X-Scanner") != "1":          # other web pages cannot send this header here
                return self.send(403, "text/plain", b"refused")
            args = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            self.send(200, "application/json", json.dumps(_answer(app, self.path.removeprefix("/api/"), args)).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = f"http://127.0.0.1:{port}/"
    print(f"The scanner is open at {address}\nPress Ctrl+C to close it.", flush=True)
    if show:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def _answer(app, name, args):
    try:
        return app.answer(name, args)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}"}


def colab(folder="/content"):
    """Show the page under the notebook cell."""
    from google.colab import output
    from IPython.display import HTML, JSON, clear_output, display

    from .networks import Model

    app = App(Tiles(cache=os.path.join(folder, "tiles")), Model(), os.path.join(folder, "scans"))
    output.register_callback("scanner", lambda name, args: JSON(_answer(app, name, args)))
    clear_output(wait=True)         # what was written while it was starting
    display(HTML(page(app.setup("colab"))))
