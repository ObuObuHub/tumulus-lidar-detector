# tumulus-lidar-detector

Finds probable burial mounds (tumuli, kurgans) on ploughed plains, in airborne LiDAR, including mounds that ploughing
has partly erased. Each place comes with its chance of being a mound, its height and width, a picture of the relief and
its coordinates.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ObuObuHub/tumulus-lidar-detector/blob/main/demo.ipynb)
**Run it in your browser, with nothing to install:** press ▶, tap the map and scan.
Open a place to turn it in 3D; a higher vertical exaggeration brings out the faint mounds.
*Test yourself* shows the relief first: mark the mounds you see, then compare.

![A mound opened in the scanner](assets/figs/scanner.jpg)

![Search, measure, judge](assets/figs/fig1_how_it_works.png)

## Results

| | Version 2.1 | 2.0 | 1 | ADAF¹ |
|---|---|---|---|---|
| **South-west Romania**, 1,000 km² of plain, first 100 places: mounds/something else | **85/4** | 76/12 | 64/32 | 39/53 |
| **North-east Romania**, never seen before, 200 km²: known mounds found (97 in all)/other places listed | **69/17** | 63/40 | | |

¹ Public detector trained on Irish and British sites (Čož et al. 2026), used as published.

- **New in 2.1:** the network also learned from faint mounds drawn on old maps and recognised by the author on the relief.
- **Resolution:** made for 0.5 m. On the same ground at 5 m, with a list just as long, it still finds 55 of 58 mounds.
- **Not found:** levelled mounds, most of the low and wide ones, and small barrows: in the Netherlands and Poland it
  finds very few. In hills it was tested only a little.

“Mound” means read as a mound on the relief, not checked in the field. Method, tests and limits: **[STUDY.md](STUDY.md)**.

## On your computer

```
pip install -r requirements.txt
python -m scanner
```

opens the scanner in your browser. From the command line:

```
python -m scanner --at 44.0512,23.5220 --km 3
python -m scanner --place "Catane, Dolj" --km 5
python -m scanner --box 23.50 44.00 23.70 44.10
```

The box takes west, south, east and north, in degrees. The list (CSV, KML, GPX, GeoJSON) and a page with pictures are
written to `~/mound-scans`. Terrain is downloaded as needed; `--tiles FOLDER` uses tiles already on your computer.

## Data and credits

- **Terrain:** ANCPI, *LAKI III* national LiDAR, from this project's copy,
  [`tumulus-lidar-tiles`](https://github.com/ObuObuHub/tumulus-lidar-tiles) (Dolj, Gorj, Mehedinți, Caraș-Severin;
  © ANCPI, unmodified). ANCPI no longer serves these tiles; to our knowledge this is the only public copy.
- **Mounds:** Denmark, *Fund og Fortidsminder*; Romania, recognised on the relief; north-east test, M. Niculiță (2020).
- **Old maps in the scanner:** [geo-spatial.org](https://www.geo-spatial.org/vechi/articole/eHarta), eHarta.
- Author: **Chiper-Leferman Andrei** (ObuObuHub). Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi**
  for their guidance and advice.

Version 1 stays available: [STUDY_v1.md](STUDY_v1.md), `tools/`.

## License

Code: **MIT** ([LICENSE](LICENSE)). Model weights, docs and figures: **CC-BY-4.0**, with attribution to
Chiper-Leferman Andrei.
