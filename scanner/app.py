"""The page of the scanner and what answers it: a small server on this computer, or a Colab notebook."""
import json
import os
import re
import threading

from . import export, job, pictures

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [1, 2, 3, 5, 10]
OPEN_BY_ITSELF = 400        # km2: up to here a saved page also carries the relief
STANDING = 300              # places: up to here it also carries the views in 3D


def page(setup):
    with open(os.path.join(HERE, "page.html"), encoding="utf-8") as f:
        html = f.read()
    data = json.dumps(setup, ensure_ascii=False).replace("</", "<\\/")
    return re.sub(r"/\*SETUP\*/.*?/\*END\*/", lambda _: data, html, count=1, flags=re.S)


def coverage():
    with open(os.path.join(HERE, "coverage.geojson")) as f:
        return json.load(f)


def saved_page(scan, text=None):
    """The result as one HTML file: opens anywhere, without the scanner."""
    ground, relief, places = scan.ground(), [], scan.places()
    if len(places) <= STANDING:
        places = [dict(p, block=scan.block(p["e"], p["n"])) for p in places]
    if ground["asked"] <= OPEN_BY_ITSELF:
        relief = [[name, bounds, pictures.data_uri(scan.relief(name), "webp")] for name, bounds in scan.reliefs()]
    return page({"mode": "file", "text": text or {}, "result": {
        "progress": {"state": "done"}, "news": "1", "places": places, "ground": ground, "reliefs": relief,
        "outline": pictures.outline(*scan.box)}})


class App:
    """Answers the page. One scan runs at a time."""

    def __init__(self, tiles, model, folder, text=None):
        self.tiles, self.model, self.text = tiles, model, text or {}
        self.folder = os.path.expanduser(folder)
        self.scans, self.sent = {}, {}
        self._lock = threading.Lock()

    def answer(self, name, args):
        if name not in ("scan", "again", "look", "stop", "relief", "block", "file"):
            raise KeyError(name)
        with self._lock:
            return getattr(self, name)(**args)

    def scan(self, lat, lon, km):
        box = job.box_around(float(lat), float(lon), min(float(km), max(SIZES)))
        west, south, east, north = box
        squares = [(n, e) for n in range(south // 1000, (north - 1) // 1000 + 1) for e in range(west // 1000, (east - 1) // 1000 + 1)]
        if not any(self.tiles.exists(*s) for s in squares):
            return {"error": "outside"}
        for other in self.scans.values():
            other.stop()
        id = "_".join(map(str, box))
        folder = os.path.join(self.folder, f"{id}_model{self.model.version}")
        self.scans[id] = scan = job.Scan(box, folder, self.tiles, self.model)
        self.sent[id] = set()
        scan.start()
        return {"id": id, "outline": pictures.outline(*box)}

    def again(self, id):
        self.scans[id].start()
        return {"id": id, "outline": pictures.outline(*self.scans[id].box)}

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
        return {"progress": progress, "news": news, "places": scan.places(), "ground": scan.ground(), "reliefs": reliefs}

    def relief(self, id, name):
        return {"data": pictures.data_uri(self.scans[id].relief(name), "webp")}

    def block(self, id, e, n):
        return self.scans[id].block(e, n)

    def file(self, id, kind):
        scan = self.scans[id]
        text = saved_page(scan, self.text) if kind == "html" else export.FORMATS[kind](scan.places())
        return {"name": f"mounds.{kind}", "text": text}


def serve(app, port=8765, show=True):
    """Run the page on this computer only."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    home = page({"mode": "server", "text": app.text, "coverage": coverage(), "sizes": SIZES}).encode()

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
            found = re.fullmatch(r"/relief/([\d_-]+)/([\d_-]+)\.webp", path)
            if found and found[1] in app.scans:
                return self.send(200, "image/webp", app.scans[found[1]].relief(found[2]))
            self.send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.headers.get("X-Scanner") != "1":          # other web pages cannot send this header here
                return self.send(403, "text/plain", b"refused")
            args = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            try:
                reply = app.answer(self.path.removeprefix("/api/"), args)
            except Exception as e:
                import traceback
                traceback.print_exc()
                reply = {"error": f"{type(e).__name__}: {e}"}
            self.send(200, "application/json", json.dumps(reply).encode())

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


def colab(folder="/content"):
    """Show the page under the notebook cell."""
    from google.colab import output
    from IPython.display import HTML, JSON, display

    from .networks import Model
    from .tiles import Tiles

    app = App(Tiles(cache=os.path.join(folder, "tiles")), Model(), os.path.join(folder, "scans"))

    def answer(name, args):
        try:
            return JSON(app.answer(name, args))
        except Exception as e:
            import traceback
            traceback.print_exc()
            return JSON({"error": f"{type(e).__name__}: {e}"})

    output.register_callback("scanner", answer)
    display(HTML(page({"mode": "colab", "coverage": coverage(), "sizes": SIZES})))
