"""Command line of the scanner.

    python -m scanner                                   open the scanner in the browser
    python -m scanner --at 44.043,23.522 --km 3         scan a square around a point
    python -m scanner --place "Catane, Dolj" --km 5     scan a square around a village
    python -m scanner --place "Catane, Dolj" --commune  scan the whole commune
    python -m scanner --box 23.50 44.00 23.70 44.10     scan a rectangle: west south east north, in degrees
    python -m scanner --terrain my_terrain.tif          scan a terrain model of your own

A scan writes the list (Excel, CSV, KML, GPX, GeoJSON), the terrain model (GeoTIFF) and a page with pictures to its folder.
If it is interrupted, the same command continues from where it stopped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import app, export, job, own, pictures, record, shaded
from .networks import Model
from .tiles import Tiles


def _asked(a):
    """The rectangle to scan, the commune if only that is asked for, and the name of the folder."""
    if a.box:
        west, south, east, north = a.box
        e, n = pictures.from_wgs.transform(np.linspace([west] * 9, [east] * 9, 9).ravel(), np.tile(np.linspace(south, north, 9), 9))
        return (2 * round(min(e) / 2), 2 * round(min(n) / 2), 2 * round(max(e) / 2), 2 * round(max(n) / 2)), None, "_".join(f"{v:g}" for v in a.box)
    if a.at:
        lat, lon = (float(v) for v in a.at.replace(" ", "").split(","))
        name = f"{lat:.4f}_{lon:.4f}"
    else:
        import urllib.parse
        import urllib.request
        url = "https://nominatim.openstreetmap.org/search?format=json&limit=1&countrycodes=ro&q=" + urllib.parse.quote(a.place)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mound-scanner"}), timeout=30) as r:
            found = json.load(r)
        if not found:
            sys.exit(f"No place called {a.place!r} was found in Romania.")
        print(found[0]["display_name"])
        lat, lon, name = float(found[0]["lat"]), float(found[0]["lon"]), "".join(c if c.isalnum() else "_" for c in a.place)
    if not a.commune:
        return job.box_around(lat, lon, a.km), None, f"{name}_{a.km:g}km"
    here = record.commune_at(*pictures.from_wgs.transform(lon, lat))
    if not here:
        sys.exit("That point is not in Romania.")
    print(f"Commune: {here.title}")
    return job.box_of(here), here, f"{name}_commune"


def main():
    p = argparse.ArgumentParser(prog="python -m scanner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--at", metavar="LAT,LON")
    p.add_argument("--place", metavar="NAME")
    p.add_argument("--box", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    p.add_argument("--km", type=float, default=3, help="side of the square (default 3)")
    p.add_argument("--commune", action="store_true", help="the whole commune instead of a square")
    p.add_argument("--terrain", nargs="+", metavar="FILE", help="your own terrain model: GeoTIFF or ASCII grid, in cells of 5 m or finer")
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
    if not (a.at or a.place or a.box or a.terrain):
        return app.serve(app.App(tiles, Model(), a.out or "~/mound-scans", text), a.port, not a.no_browser)

    mine = None
    if a.terrain:
        folder = os.path.expanduser(a.out or os.path.join("~/mound-scans", os.path.splitext(os.path.basename(a.terrain[0]))[0]))
        try:
            mine = {"id": "own", **own.cut(a.terrain, os.path.join(folder, "tiles"))}
        except own.TerrainError as e:
            sys.exit(str(e))
        print(f"{mine['name']}: {mine['km2']:.0f} km2, {mine['system']}" + (" (assumed: the file does not name its coordinate system)" if mine["guessed"] else ""))
        box, commune, tiles = mine["box"], None, Tiles([os.path.join(folder, "tiles")], download=False)
    else:
        box, commune, name = _asked(a)
        folder = os.path.expanduser(a.out or os.path.join("~/mound-scans", name))
    try:
        scan = job.Scan(box, folder, tiles, Model(), commune, mine["name"] if mine else commune.title if commune else a.place or "", mine)
    except ValueError as e:
        sys.exit(str(e))
    print(f"{sum((e - w) * (n - s) for w, s, e, n in scan.pieces) / 1e6:.0f} km2 in {len(scan.pieces)} pieces, {len(scan.results)} already done")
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
    if scan.sites is None:
        try:
            scan.ask_register()
        except record.RegisterError as e:
            print(f"The register of archaeological sites did not answer, so the list does not say which places are registered: {e}")
    places, ground = scan.places(), scan.ground()
    for kind in export.FORMATS:
        export.write(places, kind, os.path.join(folder, f"mounds.{kind}"))
    if any(cell == shaded.HEIGHTS for cell, _ in ground["lidar"]):
        scan.terrain(os.path.join(folder, "terrain.tif"))
    with open(os.path.join(folder, "mounds.html"), "w", encoding="utf-8") as f:
        f.write(app.saved_page(os.path.basename(folder), scan, text))
    n = {k: sum(q["kind"] == k for q in places) for k in job.ORDER}
    print(f"{n['probable']} probable mounds, {n['look']} worth a second look, {n['hillside']} on hillsides")
    if ground["lidar"]:
        print("LiDAR: " + "; ".join(f"{export.resolution(cell)} on {km2:.1f} km2" for cell, km2 in ground["lidar"]))
    if ground["nodata"] >= 0.05:
        print(f"NOT scanned, no terrain data: {ground['nodata']:.1f} of {ground['asked']:.0f} km2")
    if ground["failed"]:
        print(f"NOT scanned, download failed: {ground['failed']:.1f} of {ground['asked']:.0f} km2; run the same command again")
    if scan.state == "stopped":
        print("Stopped before the end; run the same command again to continue.")
    print(os.path.join(folder, "mounds.html"))


if __name__ == "__main__":
    main()
