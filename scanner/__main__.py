"""Command line of the scanner.

    python -m scanner                                   open the scanner in the browser
    python -m scanner --at 44.043,23.522 --km 3         scan a square around a point
    python -m scanner --place "Catane, Dolj" --km 5     scan a square around a village
    python -m scanner --box 23.50 44.00 23.70 44.10     scan a rectangle: west south east north, in degrees

A scan writes the list (CSV, KML, GPX, GeoJSON) and a page with pictures to its folder. If it is interrupted, the same
command continues from where it stopped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import app, export, job, pictures
from .networks import Model
from .tiles import Tiles


def _box(a):
    if a.at:
        lat, lon = (float(v) for v in a.at.replace(" ", "").split(","))
        return job.box_around(lat, lon, a.km), f"{lat:.4f}_{lon:.4f}_{a.km:g}km"
    if a.place:
        import urllib.parse
        import urllib.request
        url = "https://nominatim.openstreetmap.org/search?format=json&limit=1&countrycodes=ro&q=" + urllib.parse.quote(a.place)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mound-scanner"}), timeout=30) as r:
            found = json.load(r)
        if not found:
            sys.exit(f"No place called {a.place!r} was found in Romania.")
        print(found[0]["display_name"])
        return job.box_around(float(found[0]["lat"]), float(found[0]["lon"]), a.km), "".join(c if c.isalnum() else "_" for c in a.place) + f"_{a.km:g}km"
    west, south, east, north = a.box
    e, n = pictures.from_wgs.transform(np.linspace([west] * 9, [east] * 9, 9).ravel(), np.tile(np.linspace(south, north, 9), 9))
    grid = (2 * round(min(e) / 2), 2 * round(min(n) / 2), 2 * round(max(e) / 2), 2 * round(max(n) / 2))
    return grid, "_".join(f"{v:g}" for v in a.box)


def main():
    p = argparse.ArgumentParser(prog="python -m scanner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--at", metavar="LAT,LON")
    p.add_argument("--place", metavar="NAME")
    p.add_argument("--box", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    p.add_argument("--km", type=float, default=3, help="side of the square (default 3)")
    p.add_argument("--out", help="folder for the result")
    p.add_argument("--tiles", action="append", default=[], metavar="FOLDER", help="folder with terrain tiles already on this computer")
    p.add_argument("--offline", action="store_true", help="never download")
    p.add_argument("--labels", metavar="FILE", help="JSON with the page's texts in another language")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    tiles, text = Tiles(a.tiles, download=not a.offline), {}
    if a.labels:
        with open(a.labels, encoding="utf-8") as f:
            text = json.load(f)
    if not (a.at or a.place or a.box):
        return app.serve(app.App(tiles, Model(), a.out or "~/mound-scans", text), a.port, not a.no_browser)

    box, name = _box(a)
    folder = os.path.expanduser(a.out or os.path.join("~/mound-scans", name))
    try:
        scan = job.Scan(box, folder, tiles, Model())
    except ValueError as e:
        sys.exit(str(e))
    print(f"{(box[2] - box[0]) * (box[3] - box[1]) / 1e6:.0f} km2 in {len(scan.pieces)} pieces, {len(scan.results)} already done")
    scan.start()
    while scan.thread.is_alive():
        try:
            scan.thread.join(2)
        except KeyboardInterrupt:
            print("\nStopping after the current piece; run the same command again to continue.")
            scan.stop()
        s = scan.progress()
        left = "" if s["left"] is None else f", about {max(1, round(s['left'] / 60))} min left"
        print(f"\r{s['share']:4.0%}  {len(scan.places())} places{left}      ", end="", flush=True)
    print()
    if scan.state == "error":
        sys.exit(f"The scan stopped because of an error: {scan.error}")
    places, ground = scan.places(), scan.ground()
    for kind, write in export.FORMATS.items():
        with open(os.path.join(folder, f"mounds.{kind}"), "w", encoding="utf-8") as f:
            f.write(write(places))
    with open(os.path.join(folder, "mounds.html"), "w", encoding="utf-8") as f:
        f.write(app.saved_page(scan, text))
    n = {k: sum(q["kind"] == k for q in places) for k in job.ORDER}
    print(f"{n['probable']} probable mounds, {n['look']} worth a second look, {n['hillside']} on hillsides")
    if ground["nodata"] >= 0.05:
        print(f"NOT scanned, no terrain data: {ground['nodata']:.1f} of {ground['asked']:.0f} km2")
    if ground["failed"]:
        print(f"NOT scanned, download failed: {ground['failed']:.1f} of {ground['asked']:.0f} km2; run the same command again")
    if scan.state == "stopped":
        print("Stopped before the end; run the same command again to continue.")
    print(os.path.join(folder, "mounds.html"))


if __name__ == "__main__":
    main()
