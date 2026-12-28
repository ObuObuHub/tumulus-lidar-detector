# tumulus-lidar-detector

Finds probable burial mounds (tumuli, kurgans) in airborne LiDAR of ploughed plains, including part of those worn down to
less than a metre. Each detection comes with a view in 3D, its height, diameter and coordinates, and the registered site
it belongs to, if there is one.

**[Mound and enclosure scanner](https://obuobuhub.github.io/mound-enclosure-scanner/):** finds burial mounds and enclosures together, in your browser, on a computer, a tablet or a phone.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ObuObuHub/tumulus-lidar-detector/blob/main/demo.ipynb)
**Run it in your browser, with nothing to install:** press ▶, tap the map anywhere in Romania and scan a square or a whole
commune.
Open a place to turn it in 3D under the relief, a satellite picture or the old map. *Download* gives everything in one
file: a picture of the whole area and of every mound, an Excel table, points for Google Earth and GPS, and a page that
opens anywhere.

*Scan my own terrain model* takes a GeoTIFF or an ASCII grid, in any coordinate system, with cells of 5 m or finer.

![A mound opened in the scanner](assets/figs/scanner.jpg)

![Detection, measurement, classification](assets/figs/fig1_how_it_works.png)

## LiDAR resolution

![Resolution of the LiDAR terrain models across Romania](assets/figs/resolution.png)

The scanner shows the resolution before each scan and beside each place it finds. The finer it is, the more it finds: of the
same mounds of Dolj, all 1 m or higher, 75% at 0.5 m and about half at 5 m. Except at 0.5 m and 1 m, mounds lower than about
1 m are not listed.

Only at 0.5 m are the heights read as they were published. Elsewhere they are worked back from the shaded pictures of
[RO-LiDAR GeoQuickView](https://arxiv.org/abs/2606.08876) (A. Hegyi) and are approximate, as a rule too low.

## Results

In two areas of north-east Romania, where it was not trained, it finds 78% and 77% of the mounds that still rise 1 m or
more, the same share as in Dolj, where some of the mounds were used in training. These were found in the original heights;
in the shaded pictures, which are what the scanner reads there, it finds 48% of those of the Jijia Hills.

![All 97 mounds of the Jijia Hills, found and missed](assets/figs/north_east.jpg)

The 97 mounds of the Jijia Hills, mapped and checked in the field by M. Niculiță. Relief rebuilt from Niculiță (2020),
CC BY 4.0.

Of the 56 places it lists there as probable mounds, 50 are among them. New places have not been checked in the field.

The study: **[STUDY.md](STUDY.md)**.

## On your computer

```
pip install -r requirements.txt
python -m scanner
```

opens the scanner in your browser. From the command line:

```
python -m scanner --at 44.0512,23.5220 --km 3
python -m scanner --place "Catane, Dolj" --commune
python -m scanner --box 23.50 44.00 23.70 44.10
python -m scanner --terrain my_terrain.tif
```

The box takes west, south, east and north, in degrees. The list (Excel, CSV, KML, GPX, GeoJSON), a page with pictures and,
where its heights are published, the terrain model (GeoTIFF) are written to `~/mound-scans`. Terrain is downloaded as
needed; `--tiles FOLDER` uses tiles already on your computer.

## Data and credits

- **Terrain:** *LAKI III* airborne LiDAR, © ANCPI, unmodified, for the counties of Dolj, Gorj, Mehedinți and
  Caraș-Severin, from this project's copy, [`tumulus-lidar-tiles`](https://github.com/ObuObuHub/tumulus-lidar-tiles).
  For the rest of Romania, *RO-LiDAR GeoQuickView*, A. Hegyi ([arXiv:2606.08876](https://arxiv.org/abs/2606.08876)), data
  © ANCPI, read from its web maps as needed; the broad shape of the land from
  [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Mapzen), produced using Copernicus data and information
  funded by the European Union (EU-DEM), and SRTM, courtesy of the U.S. Geological Survey.
- **Mounds:** Denmark, *Fund og Fortidsminder*; Romania, National Archaeological Record (RAN), old maps and our readings
  of the relief; Jijia Hills, M. Niculiță (2020).
- **In the scanner:** old maps from [geo-spatial.org](https://www.geo-spatial.org/vechi/articole/eHarta), eHarta; registered
  sites from RAN, National Institute of Heritage; satellite pictures © Esri, Maxar; borders of communes © ANCPI, CC BY 4.0.
- Author: **Chiper-Leferman Andrei** (ObuObuHub). Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi**
  for their guidance and advice.

## Cite

Chiper-Leferman, A. (2026). *Detecting burial mounds in Romanian LiDAR*. Zenodo.
https://doi.org/10.5281/zenodo.25642065

## License

Code: **MIT** ([LICENSE](LICENSE)). Model weights, docs and figures: **CC-BY-4.0**, with attribution to
Chiper-Leferman Andrei.
