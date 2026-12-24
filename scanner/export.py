"""The list of places as files: table, Google Earth, phone GPS, GIS, and a page that opens by itself."""
import csv
import io
import json
from xml.sax.saxutils import escape

KINDS = {"probable": "probable mound", "look": "worth a second look", "hillside": "on a hillside"}


def _line(p):
    chance = "" if p["chance"] is None else f"{p['chance']:.0%} chance, "
    return f"{KINDS[p['kind']]}: {chance}{p['height']:.1f} m high, {p['width']} m wide"


def table(places):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow("nr lat lon group chance_percent height_m width_m slope_deg stereo70_east stereo70_north".split())
    for p in places:
        w.writerow([p["id"], p["lat"], p["lon"], KINDS[p["kind"]], "" if p["chance"] is None else round(100 * p["chance"]),
                    p["height"], p["width"], p["slope"], p["e"], p["n"]])
    return out.getvalue()


def kml(places):
    colour = {"probable": "ff1f40b5", "look": "ff1b8ac9", "hillside": "ff7a7a7a"}
    style = "".join(f'<Style id="{k}"><IconStyle><color>{c}</color><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png'
                    f"</href></Icon></IconStyle></Style>" for k, c in colour.items())
    marks = "".join(f"<Placemark><name>{p['id']}</name><description>{escape(_line(p))}</description><styleUrl>#{p['kind']}</styleUrl>"
                    f"<Point><coordinates>{p['lon']},{p['lat']}</coordinates></Point></Placemark>\n" for p in places)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Possible burial mounds</name>{style}\n{marks}</Document></kml>\n'


def gpx(places):
    marks = "".join(f'<wpt lat="{p["lat"]}" lon="{p["lon"]}"><name>{p["id"]}</name><desc>{escape(_line(p))}</desc></wpt>\n' for p in places)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="mound-scanner" xmlns="http://www.topografix.com/GPX/1/1">\n{marks}</gpx>\n'


def geojson(places):
    keep = "id kind chance height width slope".split()
    return json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]}, "properties": {k: p[k] for k in keep}}
        for p in places]})


FORMATS = {"csv": table, "kml": kml, "gpx": gpx, "geojson": geojson}
