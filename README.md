# tumulus-lidar-detector

Finds probable burial mounds (tumuli, kurgans) on the plains of south-west Romania, in airborne LiDAR at 0.5 m.
Each place comes with its chance of being a mound, its height and width, a picture of the relief and its coordinates.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ObuObuHub/tumulus-lidar-detector/blob/main/demo.ipynb)
**Run it in your browser, on a computer or a phone, with nothing to install:** press ▶, tap the map and scan.
*Test yourself* shows the relief first: mark the mounds you see, then compare.

## How it works

![Search, measure, judge](assets/figs/fig1_how_it_works.png)

- The network reads heights, not a shaded picture. It learned from Danish and Romanian mounds, and from many places that
  are not mounds.
- The measurements are weighed by a logistic regression, fitted on places already judged.
- A place in Dolj, where most examples come from, is never judged by a model that has learned from its area.

## Results

| Blind tests: mounds / something else / unsure | This detector | Version 1 | ADAF¹ |
|---|---|---|---|
| Plain, 1,000 km², first 100 places | **78 / 11 / 11** | 64 / 32 / 4 | 39 / 53 / 8 |
| Mostly hills, 476 km², first 48 places | **12 / 22 / 14** | 7 / 37 / 4 | 1 / 43 / 4 |

¹ Public detector trained on Irish and British sites (Čož et al. 2026), used as published, at 1 m resolution.

Only the best of these places are good enough to be listed as probable mounds: 91 on the plain (76 mounds, 9 something
else, 6 unsure) and 5 in the hills (3 mounds, 2 unsure).

| Known mounds listed as probable | This detector | Version 1 |
|---|---|---|
| Registered tumuli with a clear shape (RAN) | 24 of 25 | 23 of 25 |
| Register of tumuli (eISM), those with LiDAR data | 16 of 41 | 15 of 41 |
| Barrow cemetery at Milostea | 8 of 20 | 3 of 20 |

“Mound” means read as a mound on the relief, not checked in the field. Mounds levelled by ploughing are not found, and
most low, wide ones are missed. Method, tests and limits: **[STUDY.md](STUDY.md)**.

## On your computer

```
pip install -r requirements.txt
python -m scanner
```

opens the scanner in your browser. Or, straight from the command line:

```
python -m scanner --at 44.0512,23.5220 --km 3
python -m scanner --place "Catane, Dolj" --km 5
python -m scanner --box 23.50 44.00 23.70 44.10
```

The last form takes west, south, east and north, in degrees. The list (CSV, KML, GPX, GeoJSON) and a page with
pictures are written to `~/mound-scans`. An interrupted scan continues from where it stopped, and ground without
terrain data is reported. Terrain is downloaded as needed; `--tiles FOLDER` uses tiles already on your computer.

## Data and credits

- **Terrain:** ANCPI, *LAKI III* national LiDAR (Romania). ANCPI no longer serves these tiles (checked 23 December
  2026); the scanner uses this project's copy, [`tumulus-lidar-tiles`](https://github.com/ObuObuHub/tumulus-lidar-tiles)
  (Dolj, Gorj, Mehedinți, Caraș-Severin; © ANCPI, unmodified), to our knowledge the only one still downloadable.
- **Examples of mounds:** Denmark, *Fund og Fortidsminder* (Rundhøj); Romania, mounds recognised on the relief.
- Author: **Chiper-Leferman Andrei** (ObuObuHub).

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice.

## Version 1

The detector used until December 2026 stays available: [STUDY_v1.md](STUDY_v1.md), `tools/`, `combined_cnn.pt`,
`multichannel_cnn.pt` and `assets/`.

## License

- **Code** (`scanner/`, `tools/`): **MIT**, see [LICENSE](LICENSE).
- **Model weights, docs and figures:** **CC-BY-4.0** — free to use, share and adapt, including commercially, with
  attribution to Chiper-Leferman Andrei.
