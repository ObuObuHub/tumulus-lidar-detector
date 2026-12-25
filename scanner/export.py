"""The list of places as files: tables, Google Earth, phone GPS, GIS."""
import csv
import io
import json
import zipfile
from xml.sax.saxutils import escape

from .shaded import HEIGHTS

KINDS = {"probable": "probable mound", "look": "worth a second look", "hillside": "on a hillside"}
COLOURS = {"probable": "ff1f3dcc", "look": "ff1b8ac9", "hillside": "ff7a7a7a"}
COLUMNS = ("nr group height_m diameter_m volume_m3 altitude_m lidar heights lat lon east north crs commune county siruta "
           "ran_code ran_name ran_distance_m").split()


def resolution(cell):
    """"1+5" -> "1 m, in places 5 m"."""
    return cell and ", in places ".join(f"{m} m" for m in cell.split("+"))


def record(p):
    """Everything known about a place. The diameter is that of the base; `lidar` is the resolution of the terrain model, and
    `heights` says whether its heights were read or worked back from shaded pictures; east and north are in Stereo 70, or in the
    system of the user's own terrain, which `crs` names; RAN is the National Archaeological Record of Romania."""
    site = p["site"] or {}
    return dict(zip(COLUMNS, (p["id"], KINDS[p["kind"]], p["height"], p["base"], p["volume"], p["altitude"], resolution(p["lidar"]),
                              "measured" if p["lidar"] in (None, HEIGHTS) else "approximate", p["lat"], p["lon"], p["x"], p["y"], p["crs"],
                              p["commune"], p["county"], p["siruta"], site.get("code"), site.get("name"), site.get("distance"))))


def _line(p):
    site, about = p["site"], "" if p["lidar"] in (None, HEIGHTS) else "about "
    return f"{KINDS[p['kind']]}, {about}{p['height']:.1f} m high" + (f", {p['base']} m across" if p["base"] else "") + (
        f". LiDAR {resolution(p['lidar'])}" if p["lidar"] else "") + (f". RAN {site['code']} {site['name']}" if site and site["code"] else "")


def table(places):
    """CSV; for programs also the model's score of each place."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([*COLUMNS, "score"])
    w.writerows([*record(p).values(), p["score"]] for p in places)
    return out.getvalue()


def excel(places):
    """The table for Excel, whose reading of CSV depends on the language of the computer."""
    main, doc, pack = ("http://schemas.openxmlformats.org/" + s for s in ("spreadsheetml/2006/main", "officeDocument/2006/relationships", "package/2006/"))
    rows = [COLUMNS] + [["" if v is None else v for v in record(p).values()] for p in places]
    letter = [chr(65 + i) for i in range(len(COLUMNS))]

    def cell(v, i, r):
        if v == "":
            return ""
        if isinstance(v, (int, float)):
            return f'<c r="{letter[i]}{r}"><v>{v}</v></c>'
        return f'<c r="{letter[i]}{r}" t="inlineStr"{"" if r > 1 else " s=" + chr(34) + "1" + chr(34)}><is><t>{escape(v)}</t></is></c>'

    wide = "".join(f'<col min="{i + 1}" max="{i + 1}" width="{min(50, 3 + max(len(str(r[i])) for r in rows))}" customWidth="1"/>' for i in range(len(COLUMNS)))
    body = "".join(f'<row r="{r}">{"".join(cell(v, i, r) for i, v in enumerate(row))}</row>' for r, row in enumerate(rows, 1))
    parts = {
        "[Content_Types].xml": f'<Types xmlns="{pack}content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                               '<Default Extension="xml" ContentType="application/xml"/>' + "".join(
                                   f'<Override PartName="/xl/{path}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.{kind}+xml"/>'
                                   for path, kind in (("workbook", "sheet.main"), ("worksheets/sheet1", "worksheet"), ("styles", "styles"))) + "</Types>",
        "_rels/.rels": f'<Relationships xmlns="{pack}relationships"><Relationship Id="rId1" Type="{doc}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{doc}"><sheets><sheet name="Mounds" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{pack}relationships"><Relationship Id="rId1" Type="{doc}/worksheet" Target="worksheets/sheet1.xml"/>'
                                      f'<Relationship Id="rId2" Type="{doc}/styles" Target="styles.xml"/></Relationships>',
        "xl/styles.xml": f'<styleSheet xmlns="{main}"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
                         '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
                         '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>'
                         '<cellXfs count="2"><xf xfId="0"/><xf xfId="0" fontId="1" applyFont="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>',
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{main}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                                    f"<cols>{wide}</cols><sheetData>{body}</sheetData></worksheet>"}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items():
            z.writestr(name, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + text)
    return out.getvalue()


def kml(places):
    style = "".join(f'<Style id="{k}"><IconStyle><color>{c}</color><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png'
                    f"</href></Icon></IconStyle></Style>" for k, c in COLOURS.items())
    marks = "".join(f"<Placemark><name>{p['id']}</name><description>{escape(_line(p))}</description><styleUrl>#{p['kind']}</styleUrl>"
                    f"<Point><coordinates>{p['lon']},{p['lat']}</coordinates></Point></Placemark>\n" for p in places)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Possible burial mounds</name>{style}\n{marks}</Document></kml>\n'


def gpx(places):
    marks = "".join(f'<wpt lat="{p["lat"]}" lon="{p["lon"]}"><name>{p["id"]}</name><desc>{escape(_line(p))}</desc></wpt>\n' for p in places)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="mound-scanner" xmlns="http://www.topografix.com/GPX/1/1">\n{marks}</gpx>\n'


def geojson(places):
    return json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]}, "properties": record(p)} for p in places]}, ensure_ascii=False)


FORMATS = {"csv": table, "xlsx": excel, "kml": kml, "gpx": gpx, "geojson": geojson}


def write(places, kind, path):
    content = FORMATS[kind](places)
    with open(path, "wb") as f:
        f.write(content if isinstance(content, bytes) else content.encode())
