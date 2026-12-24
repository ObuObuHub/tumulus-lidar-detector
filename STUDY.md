# Finding burial mounds in LiDAR on the plains of south-west Romania

Andrei Chiper-Leferman

## Abstract

We present a detector of burial mounds (kurgans, tumuli) in airborne LiDAR for the plains of south-west Romania,
where centuries of ploughing have flattened many mounds and the registers are incomplete. A small neural network
searches the ground for spots that rise from their surroundings the way a mound does; each spot is then measured, and
a logistic regression fitted on places already judged weighs the measurements into one score. Version 2.1 also learned
from faint mounds: the author looked for traces at places where old maps draw a mound and version 2.0 found nothing.
On 1,000 km² of plain drawn at random, 85 of its first 100 places were read as mounds and 4 as something else, against
76 and 12 for version 2.0, 64 and 32 for version 1 and 39 and 53 for a public detector trained on Irish and British
sites. In north-east Romania, on ground none of its parts had seen, it lists 69 of 97 mounds mapped by others, with 17
other places on 200 km². It works on terrain models from 0.5 to 5 m, but finds few of the barrows tried in the
Netherlands and Poland. Mounds levelled by ploughing leave almost nothing in the terrain and are not found. No place
has been checked in the field: the detector is an aid to prospection.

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
−1 to 0.5, as worth a second look. The two limits are set so that on the whole of Dolj version 2.1 lists as many places
as version 2.0: 955 and 2,209.

**Chance.** Of the places in Dolj with the same score, the share that are mounds: drawn on old maps, accepted in earlier
reviews, or, for places on no map, as the author read a random sample of them (unsure counts as not a mound). In
north-east Romania the chances shown add up to 66 mounds among the places listed; 69 are.

**Left out or set aside.** Places narrower than 16 m are left out: this loses 3 of 635 mounds accepted on review and
removes 53 of 541 other places. So are places beside gaps in the data. Places on slopes steeper than 6° are listed
last, without a chance, because the tests did not cover them. Two places closer than 80 m count as two mounds only if
the ground between them drops by 20 cm.

## 3. Training data

| | Mounds | Not mounds |
|---|---|---|
| Search network | 1,500 Danish (*Fund og Fortidsminder*, Rundhøj), 219–236 Romanian, **148–186 faint Romanian** | 736 Danish, about 11,090 Romanian, 5,000 ordinary places |
| Judge | 648 in Dolj, **187 faint** | 878 in Dolj, 122 more judged or without any shape, 4,000 ordinary places at a quarter of the weight |

- **The faint mounds, new in 2.1.** The Soviet 1:50,000 map and the Romanian 1:20,000 firing plans draw hundreds of
  mounds that version 2.0 does not list. The author was shown 560 such places in Dolj and Mehedinți, first without the
  position on the map, and marked a trace at 259 of them. The networks of version 2.0 were trained further on these, for
  1,000 steps. The judge also learned from 160 places drawn from the new list and read by the author.
- Ordinary places are spots that version 2.0 proposed and then rejected, far from any known mound. They were not
  checked one by one.
- The Romanian mounds of the network are in Dolj and Mehedinți; more than half are mounds that earlier networks missed
  and the author recognised on the relief. The other places are fields, hills, villages, ploughland, dikes and false
  finds of earlier versions.
- The first 1,526 places of the judge were judged by the author (1,134) or read blind by two readers who agreed (392).
- Few of these mounds are in a register. They were accepted on their shape, not by excavation.
- All examples, mounds or not, are turned, mirrored, shifted and scaled alike.

**A place is not judged by a model that has learned from its area.** Dolj is divided into squares of 10 km, in five
groups. Five versions of the networks and of the judge were trained, each without one group, and every place is judged
by the version that has not seen its square. Two parts kept from version 1 are the exception: its small network,
trained once on 105 Romanian mounds, 80 of them in Dolj, and the mean shape of known mounds.

## 4. Tests

### 4.1 Plain and hills of south-west Romania

The ground was drawn at random; the rules and the number of places to read were written down before the scan. The first
places of all detectors were mixed with places already judged by the author, and read on the relief by two readers (see
the last line) who knew neither the detector nor the score. A place counts as a mound, or as something else, when both
say so, and as unsure otherwise. Where the author had judged a place in an earlier review, his verdict was used. Places
near training examples were left out (within 200 m in Dolj, 1 km in Mehedinți).

| Dolj, plain, 1,000 km², first 100 places | Mounds | Something else | Unsure |
|---|---|---|---|
| **Version 2.1** | **85** | **4** | 11 |
| Version 2.0 (2 places not read) | 76 | 12 | 10 |
| Version 1 | 64 | 32 | 4 |
| ADAF¹ | 39 | 53 | 8 |

¹ Barrow model of Čož et al. (2026), not retrained; run at 1 m per pixel, where it did better here than at its own 0.5 m.

- Version 2.1 was read on the ground already used for version 2.0, with the verdicts given then; the 14 places without
  one went to two new blind readers. They recognised 9 of 10 known mounds each, but only 7 and 8 of 10 other places.
- Listed as probable (0.5 and above): 90 places, 80 mounds, 2 something else, 8 unsure. Version 2.0: 91, 75, 8 and 6 (2 not
  read).
- In the plain of Mehedinți, with networks that had not seen the squares judged, the author read places listed by only
  one of the two versions, without knowing which: 19 of 70 were mounds when only 2.1 listed them, 2 of 47 when only 2.0
  did.
- In Mehedinți, 476 km² mostly of hills, 2.1 lists 7 places as probable: 5 mounds, 1 something else, 1 not read. In the
  blind test of version 2.0 its first 48 places there were 12 mounds, 22 something else and 14 unsure.
- Version 1 was run as released, on blocks of 8 × 8 km. Its program adds up heights in single precision, which leaves
  its relief wrong by 5 to 20 cm (rms) on blocks of that size, against 1 cm on 3 × 3 km. Part of the difference comes
  from this fault.

### 4.2 Known mounds

Seen many times while the detector was built, so not blind.

| Listed as probable mounds | Version 2.1 | 2.0 | 1 |
|---|---|---|---|
| Registered tumuli with a clear shape (RAN) | 24/25 | 24/25 | 23/25 |
| Register of tumuli (eISM), those with LiDAR data | 15/41 | 16/41 | 15/41 |
| Barrow cemetery at Milostea | 10/20 | 8/20 | 3/20 |
| Plain, 16 km², mounds marked before the scan | 6/6 | 6/6 | 5/6 |

### 4.3 What is found and what is missed

832 mounds drawn on old maps in Dolj, looked for among the first 2,500 places in the county. Each place is judged by
networks that have not seen its square of 10 km.

| Today | On the maps | Version 2.1 | 2.0 |
|---|---|---|---|
| 1 m or higher, up to 44 m wide | 268 | 228 | 225 |
| 1 m or higher, wider | 157 | 89 | 80 |
| 0.3–1 m, up to 44 m wide | 63 | 40 | 33 |
| 0.3–1 m, wider | 54 | 4 | 2 |
| No visible shape | 24 | 0 | 0 |
| Drawn only on the 1:20,000 plans | 266 | 116 | 101 |
| **All** | **832** | **477** | **441** |

The gain is +36 mounds (95% CI +19 to +56). Among the first 955 places, those listed as probable, it is 384 against 365
(+19, CI +5 to +33).

Low, wide mounds rise about 23 cm above the fields beside them, and the fields themselves wave by 34 cm. Where no
shape is left there is nothing to measure: at 22 such mounds the ground is 0 cm higher than the fields beside them
(95% CI −3 to +2). Old maps show them; the terrain does not. The scanner can show both maps under the results.

### 4.4 Other regions and other resolutions

**North-east Romania.** Niculiță (2020) published the outlines of 97 mounds on 200 km² of the Jijia hills, 30 km west
of Iași, with maps of slope and curvature at 5 m, but not the heights. The heights were rebuilt from the curvature
maps; their slope agrees with the published one (correlation 0.99). No part of the detector had seen this region.

| 200 km², 97 mounds | Version 2.1 | 2.0 |
|---|---|---|
| Listed as probable | 50 mounds, 5 other places | 49 mounds, 18 other places |
| Listed in all | **69 mounds (71%, CI 61–79%), 17 other places** | 63 mounds, 40 other places |

With the same 10 other places allowed, version 2.1 finds 62 mounds and version 2.0 finds 43 (+19, CI +11 to +27). Some of
the other places look like mounds too; they count as errors here.

**Resolution.** The same ground of south-west Romania, made coarser. 58 known mounds, at the same number of other
places listed:

| 0.5 m | 1 m | 2 m | 3 m | 5 m |
|---|---|---|---|---|
| 58 | 57 | 56 | 55 | 55 |

On coarse terrain the same limits list more places, about twice as many at 5 m.

**Netherlands and Poland.** Of 87 and 49 registered barrows, on 0.5 m and 1 m terrain, 2 and 5 are listed as probable.
Many are small, 6 to 16 m wide, but of those at least 24 m wide only 5 of 36 are found. It should not be used there.

## 5. What did not help

**Version 2.1.** Each was tried with the rule written down first, and left out:

- a map of the heights as a second picture, alone or beside the relief;
- the shape of the mound as roundness on rings, or its place in the landscape (ridges, terrace edges), or its neighbours;
- a judge that ignores the width of the mound, meant for the small barrows of other countries;
- more faint mounds of the same kind: 259 of them bring no more than the first 116.

**Before.**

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
- Tested mostly on ploughed plains and low hills. In the hills of Gorj it keeps 4 of 13 mounds.
- Low and wide mounds are mostly missed, levelled ones always, and those narrower than 16 m are left out.
- The chance was worked out in Dolj. It held in north-east Romania; elsewhere it was not tried.

## 7. Next steps

Field visits to a sample of places; an archaeologist as blind reader; examples of small barrows and of mounds in hills.

## Acknowledgements

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice.

## References

- Čož, N., Corns, A., Curran, S., Kocev, D., Kokalj, Ž. (2026). Automatic detection of archaeological features from airborne laser scanning data using deep learning: Development and evaluation of the ADAF tool. *Journal of Archaeological Science: Reports* 71:105733. doi:10.1016/j.jasrep.2026.105733
- Hesse, R. (2010). LiDAR-derived Local Relief Models – a new tool for archaeological prospection. *Archaeological Prospection* 17(2):67–72. doi:10.1002/arp.374
- Niculiță, M. (2020). Geomorphometric Methods for Burial Mound Recognition and Extraction from High-Resolution LiDAR DEMs. *Sensors* 20(4):1192. doi:10.3390/s20041192. Dataset, CC BY 4.0: doi:10.5281/zenodo.3628795

---

*Tools and experiments: AI coding agent, under the author's direction and verification. The blind readers in 4.1, the reader of the registered tumuli and of the old maps in 4.2 and 4.3, and the second reader of the 16 km² were also AI agents.*
