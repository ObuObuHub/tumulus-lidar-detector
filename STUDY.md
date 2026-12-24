# Finding burial mounds in LiDAR on the plains of south-west Romania

Andrei Chiper-Leferman

## Abstract

We present a detector of burial mounds (kurgans, tumuli) in airborne LiDAR for the plains of south-west Romania,
where centuries of ploughing have flattened many mounds and the registers are incomplete. A small neural network
searches the ground for spots that rise from their surroundings the way a mound does; each spot is then measured, and
a logistic regression fitted on places already judged weighs the measurements into one score. In a blind test on
1,000 km² of plain drawn at random, 78 of its first 100 places were read as mounds and 11 as something else, against
64 and 32 for version 1 and 39 and 53 for a public detector trained on Irish and British sites. In a second county,
mostly hills, 12 of its first 48 places were read as mounds and 22 as something else. Mounds levelled by ploughing
leave almost nothing in the terrain model and are not found. No place has been checked in the field: the detector is
an aid to prospection.

## 1. Problem

Kurgans are round mounds on open ground. Ploughing has often brought them below 1 m in height at a width of tens of
metres, so the target includes worn mounds, not only clear domes. The registers are incomplete and poorly located:
they can tell how many known mounds are found, but not how many of the places found are mounds. For that, the places
have to be read by someone who does not know where they come from.

## 2. Method

![Figure 1. How it works.](assets/figs/fig1_how_it_works.png)

**Figure 1.** The three steps on 3 × 3 km of the plain of Dolj. Left: the score of the search network, 16 m apart.
Middle: height and width of one place. Right: the places kept, with their chance; the open sign marks a place worth a
second look.

**Ground.** The national terrain model (LAKI III, 0.5 m), averaged to cells of 2 m. The detector works with heights,
not with shaded pictures: shading depends on where the light comes from and hides the true height.

**Search.** The network (five strided convolutions, 190,161 parameters) looks at windows of 192 × 192 m, 16 m apart.
It sees three layers: the height above the mean of the surroundings within 10, 20 and 30 m, cut at ±0.5, ±0.5 and
±1 m. The score is the mean of three networks trained from different starting points. The best spots, at least 40 m
apart, are moved to the top of the local relief and scored again, exactly centred, in eight orientations.

**Measurements.** 24 numbers for each place:

- the score of the search network, and that of the small network of version 1, which looks at 80 × 80 m in four views;
- agreement with the mean shape of known mounds, at three sizes, and distance from their mean profile;
- the outline at half height: whether it closes, how symmetric and how regular it is;
- curvature: whether the ground is domed in every direction and drops on all sides;
- height, width at half height, and the ratio between them;
- the ground around: slope, fine and coarse roughness, share of missing data.

**Judge.** A logistic regression weighs them into one score, together with the squares of the search score and of the
width; the share of missing data only decides what is left out. From 0.5 up, a place is listed as a probable mound; from
−1 to 0.5, as worth a second look. The limit of 0.5 was set after the first blind test (section 4.1), so that on its
1,000 km² as many places are listed as version 1 kept: 91.

**Chance.** A curve fitted on 316 places from the two blind tests (section 4.1) turns the score into a chance: the
share of places with that score that were read as mounds. Unsure places count as not mounds.

**Left out or set aside.** Places narrower than 16 m are left out: this loses 3 of 635 mounds accepted on review and
removes 53 of 541 other places. So are places beside gaps in the data. Places on slopes steeper than 6° are listed
last, without a chance, because the tests did not cover them. Two places closer than 80 m count as two mounds only if
the ground between them drops by 20 cm.

## 3. Training data

| | Mounds | Not mounds |
|---|---|---|
| Search network | 1,500 Danish (*Fund og Fortidsminder*, Rundhøj), 219–236 Romanian | 736 Danish, about 11,090 Romanian |
| Judge | 648 in Dolj | 878 in Dolj |

- The Romanian mounds of the network are in Dolj and Mehedinți; more than half are mounds that earlier networks missed
  and the author recognised on the relief. The other places are fields, hills, villages, ploughland, dikes and false
  finds of earlier versions.
- The judge learned from 1,134 places judged by the author and 392 read blind by two readers who agreed.
- Few of these mounds are in a register. They were accepted on their shape, not by excavation.
- All examples, mounds or not, are turned, mirrored, shifted and scaled alike.

**A place is not judged by a model that has learned from its area.** Dolj is divided into squares of 10 km, in five
groups. Five versions of the networks and of the judge were trained, each without one group, and every place is judged
by the version that has not seen its square. Two parts kept from version 1 are the exception: its small network,
trained once on 105 Romanian mounds, 80 of them in Dolj, and the mean shape of known mounds.

## 4. Tests

### 4.1 Blind tests

The ground was drawn at random; the rules and the number of places to read were written down before the scan. The first
places of all detectors were mixed with 40 places already judged by the author, and read on the relief by two readers
(see the last line) who knew neither the detector nor the score. A place counts as a mound, or as something else, when
both say so, and as unsure otherwise. Where the author had judged a place in an earlier review, his verdict was used.
Places near training examples were left out (within 200 m in Dolj, 1 km in Mehedinți).

| | Mounds | Something else | Unsure |
|---|---|---|---|
| **Dolj, plain, 1,000 km², first 100 places** | | | |
| This detector | **78** | **11** | 11 |
| Version 1 | 64 | 32 | 4 |
| ADAF¹ | 39 | 53 | 8 |
| **Mehedinți, mostly hills, 476 km², first 48 places** | | | |
| This detector | **12** | **22** | 14 |
| Version 1 | 7 | 37 | 4 |
| ADAF¹ | 1 | 43 | 4 |

¹ Barrow model of Čož et al. (2026), not retrained; run at 1 m per pixel, where it did better here than at its own 0.5 m.

- Against version 1, in Dolj: +14 mounds (95% CI +2 to +28), −21 other places (−38 to −6). In Mehedinți: +5 (0 to
  +11) and −15 (−38 to +5), the same direction on too little ground to stand alone.
- Among the places the scanner lists as probable (0.5 and above), in Dolj 76 of 91 are mounds and 9 something else; the 91
  kept by version 1 have 63 and 24. In Mehedinți both list only 5 places, 3 mounds and 2 unsure: there the gain is only
  further down the list, and both lists were continued below their limits to reach 48.
- Version 1 was run as released, on blocks of 8 × 8 km. Its program adds up heights in single precision, which leaves
  its relief wrong by 5 to 20 cm (rms) on blocks of that size, against 1 cm on 3 × 3 km. Part of the difference comes
  from this fault.
- In Dolj the author had already judged 53 of the first 100 places of this detector, 76 of version 1 and 32 of ADAF. On
  the others alone, judged only by the two readers, the counts are 25 / 11 / 11, 5 / 15 / 4 and 9 / 51 / 8.
- The readers recognised 16 of the 20 known mounds in the first test and 18 of 20 in the second. They agreed on 83% and
  86% of the places.
- This was the second attempt in Dolj. The first candidate, without the judge, was tested on another 1,000 km² and
  did not pass its rules: 60 mounds and 33 other places, against 52 and 46 for version 1 and 44 and 48 for ADAF.
- After the tests the scanner was simplified: the search network alone proposes places, without the candidates of
  version 1. On the same 1,000 km² the released scanner finds 88 of the 91 places at or above 0.5 again; of its own
  first 100, 76 are mounds, 12 something else, 10 unsure and 2 were not read. In Mehedinți it lists 7 places as
  probable: 3 mounds, 3 unsure and 1 not read.

### 4.2 Known mounds

Seen many times while the detector was built, so not blind. None was used to train the search network or the judge; the
small network of version 1 had learned from 8 of the registered tumuli with a clear shape.

| Listed as probable mounds | This detector | Version 1 |
|---|---|---|
| Registered tumuli with a clear shape (RAN) | 24/25 | 23/25 |
| Registered tumuli with a faint shape or none (RAN) | 3/23 | 2/23 |
| Register of tumuli (eISM), those with LiDAR data | 16/41 | 15/41 |
| Barrow cemetery at Milostea | 8/20 | 3/20 |
| Plain, 16 km², mounds marked before the scan | 6/6 | 5/6 |

At Milostea, 7 more are listed as worth a second look. On the 16 km² neither version lists any other probable mound.

### 4.3 What is found and what is missed

158 mounds drawn on the Soviet 1:50,000 map, on 3,000 km² of Dolj, looked for among the first 500 places per
1,000 km². Two thirds of this ground was also used while the detector was built.

| Today | On the map | This detector | Version 1 | ADAF |
|---|---|---|---|---|
| 1 m or higher, up to 44 m wide | 68 | 54 | 46 | 48 |
| 1 m or higher, wider | 39 | 15 | 11 | 8 |
| 0.3–1 m, up to 44 m wide | 18 | 11 | 5 | 6 |
| 0.3–1 m, wider | 23 | 1 | 0 | 0 |
| No visible shape | 10 | 0 | 0 | 0 |

Low, wide mounds rise about 23 cm above the fields beside them, and the fields themselves wave by 34 cm. Where no
shape is left there is nothing to measure: at 22 such mounds the ground is 0 cm higher than the fields beside them
(95% CI −3 to +2). Old maps show them; the terrain does not.

In the hills of Gorj, of 70 places listed by version 1 (13 mounds, 57 others), this detector keeps 4 mounds and 5
others as probable. It gives fewer false finds there, but misses most mounds.

## 5. What did not help

- **More Danish mounds.** With 300, 750 and 1,500 of them the network finds 65, 63 and 66 of 108 known mounds at the
  same number of false finds. Romanian mounds missed by earlier networks did help: 556 instead of 500 of the 635 mounds
  accepted in Dolj, at the same number of false finds, in squares the network had not seen.
- **Danish mounds worn by ploughing** (186 added): no gain.
- **A layer for wide mounds** (height above the surroundings within 60 m): fewer mounds found, with or without wide
  examples.
- **Leaving out built-up areas**: in the first 100 places it removes 3 false finds and 1 mound.
- **Shaded pictures.** In version 1 only the mounds were turned during training, not the other places, so light from an
  unusual side came to mean “mound”. The search network sees heights, and all examples are turned alike.

## 6. Limits

- “Mound” here means read as a mound on the relief. No place was checked in the field or by an archaeologist, and a
  mound-shaped rise is not always a burial mound: remains of farms and natural rises can look the same.
- Tested on the plain and, briefly, in hills. In hills it lists few places as probable and misses most mounds; tops are
  less clear there, and in Mehedinți moving the centre of a place by 1 to 17 m changed its score by up to 4 points.
- Low and wide mounds are mostly missed, levelled ones always, and those narrower than 16 m are left out.
- The chance holds for this region and this LiDAR. Other countries have not been tried with this version; version 1
  transferred only in part ([STUDY_v1.md](STUDY_v1.md), section 7).

## 7. Next steps

Field visits to a sample of places; an archaeologist as blind reader; examples from the hills; old maps for the
levelled mounds. A new version needs new ground: the two blind tests are used up.

## Acknowledgements

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice.

## References

- Čož, N., Corns, A., Curran, S., Kocev, D., Kokalj, Ž. (2026). Automatic detection of archaeological features from airborne laser scanning data using deep learning: Development and evaluation of the ADAF tool. *Journal of Archaeological Science: Reports* 71:105733. doi:10.1016/j.jasrep.2026.105733
- Hesse, R. (2010). LiDAR-derived Local Relief Models – a new tool for archaeological prospection. *Archaeological Prospection* 17(2):67–72. doi:10.1002/arp.374
- Niculiță, M. (2020). Geomorphometric Methods for Burial Mound Recognition and Extraction from High-Resolution LiDAR DEMs. *Sensors* 20(4):1192. doi:10.3390/s20041192

---

*Tools and experiments: AI coding agent, under the author's direction and verification. The two blind readers in 4.1, the reader of the registered tumuli and of the old map in 4.2 and 4.3, and the second reader of the 16 km² were also AI agents.*
