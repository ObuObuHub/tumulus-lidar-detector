# Detecting plain-field burial mounds in LiDAR via cross-country morphology transfer

Andrei Chiper-Leferman

## Abstract

We present a detector of burial mounds (kurgans) in LiDAR for the plains of Romania, where centuries
of ploughing have flattened many mounds and official catalogues are incomplete. The central data idea
is **morphology transfer**: the network learns dome shape from Danish mounds, while the
counter-examples come from Romanian terrain. The core is a small CNN (~23,000 parameters), embedded in
a chain that fuses visual recognition with morphometry and with curvature filters. It recovers 37% of
41 register tumuli not used to train the network (50% of those with visible relief). In small blind tests it found
5 of 6 mounds on 16 km² of plain, but only 30% of its detections in a hilly county were judged mounds. It transfers
only partially to foreign kurgans. Its role is prospection on 0.5 m LiDAR; confirmation remains field survey.

## 1. Problem

Kurgans are round mounds on open terrain. Ploughing has often brought them below 1 m in height at tens
of meters in diameter, so the target includes scarified mounds, not only clear domes. Official
catalogues are incomplete and poorly georeferenced, so they cannot serve as a precision reference.
Automated mound detection in LiDAR already has a consistent literature — geomorphometry, marked point
processes and convolutional networks (including on kurgans).

## 2. Data and cross-country transfer

Visible Romanian positives are few. The solution: borrow the shape where mounds survive by the
thousands, and take the negatives from the working terrain; both are trained jointly.

- **Positives:** Danish mounds (*Fund og Fortidsminder*, Rundhøj, 0.4 m) plus Romanian mounds (Arad,
  Timiș, Oltenia): 1,500 + 105 for the production CNN, 21,564 + 146 for the single-channel core.
- **Negatives:** mostly Romanian (plain, hills, villages, ploughland, dikes), plus mimics from the
  model's own false positives: ~10,800 (production CNN), ~52,000 (core).
- **Label noise:** about 165 negatives of the production CNN lie within 40 m of mounds later accepted on visual
  review. Retrained without them (three seeds, equal false-alarm budget), the network alone finds 10, 11 and 10 of 12
  clear RAN mounds (6.4) outside its training data, against 5, 6 and 7 for the controls; on the register, Milostea and
  the 6.3 block the difference is small. In the full chain the retrained networks find 22 of the 25 clear RAN mounds and
  the released one 23, so the released network was kept.

Each source contributes both positives and negatives, so source identity cannot become a shortcut.
The benefit of the Danish positives is not yet demonstrated (one ablation run, within run-to-run
noise). Declared risk: the class imbalance is the biggest danger for Romanian specificity.

## 3. Model

A small CNN (~23k parameters), 128×128 px input windows covering 80 m of terrain at 2 m effective
resolution (multidirectional hillshade, lit mainly from the south-east; the production CNN adds SLRM,
slope, roughness):

```
Conv2d(→16,3×3,s2)→ReLU → Conv2d(→32)→ReLU → Conv2d(→64)→ReLU → AdaptiveAvgPool → Linear(64→1)
```

Small by design: a large network would memorize the source, not the shape. By construction, the
positive class is dome symmetry, not prominence, so it also fires on scarified mounds.

![Figure 1. The detection chain.](assets/figs/fig1_pipeline.png)

The production chain (Figure 1): a matched filter proposes candidates; two independent lines of
evidence — the morphometric signature (Mahalanobis distance on shape descriptors) and the 4-channel
CNN (hillshade, SLRM, slope, roughness) — are fused noisy-OR into one score with one threshold
(a candidate passes if it *looks like* OR *has the geometry of* a mound; the fusion has AUROC 0.92
in cross-validation on the fitting set, not blind); curvature and contour filters then cut the mimics.
Candidates with more than 5% missing data within 100 m are dropped: gaps are filled before scanning,
and the edge of a filled gap looks like a step.

## 4. Detection on flattened mounds

![Figure 2. Three mounds, from erased to prominent.](assets/figs/fig2_flattened_mounds.png)

**Figure 2.** Three mounds accepted on visual review (0.65 / 2.12 / 4.82 m): the diameter stays ~32 m
while the height nearly vanishes, so the detector works on shape, not amplitude. In all figures the hillshade
is the network's input, lit mainly from the south-east: a mound is dark on its north-west side.

## 5. Discriminating mimics

Mimics (natural undulations, spoil heaps, dikes, ploughland) match the mound both in shape and in
setting. Two choices address them: the recognition + morphometry fusion (each catches what the other
misses), and curvature as a filter after the network (Grad-CAM showed the network confuses linear
banks with domes; curvature was noise inside the network, but signal as a filter).

Measured on 541 mimics and 635 visually reviewed mound candidates: no single signal dominates, but combined they give AUC 0.94 (0.85 on 292 held-out candidates); the strongest are contour
linearity and circularity. The inspiration came from the ABCD criteria of dermatoscopy. Curvature as a
fifth input channel helps in other work; here it was noise, so we use it as a filter, not as an input.

![Figure 3. Grad-CAM: attention on real mounds (top) vs false positives (bottom).](assets/figs/fig3_gradcam.png)

## 6. Evaluation

### 6.1 Official register

48 eISM tumuli (Dolj, Olt) in the 0.5 m coverage area; 7 have no LiDAR data at the registered point, leaving 41.
None was used to train the network. 9 of the 15 recovered were among the reviewed candidates used to fit the mimic
filters, but the filters do not drive the result: without them the chain recovers the same 15/41. Detection within 50 m:

| Subset | Recovered |
|---|---|
| All with LiDAR data | **15/41 = 37%** (95% CI 24–52%) |
| Visible relief (SLRM peak ≥ 0.3 m with a dome-like shape) | 13/26 = 50% |
| No visible relief | 2/15 = 13% |

On visual review, none of the 13 missed mounds with visible relief shows a recognisable dome: the
automatic criterion overcounts, and the register states no positional precision. The register is
incomplete (50 tumuli in Dolj), so it measures recall, not precision.

### 6.2 Catane (development area)

Full scan at real prevalence, ~57 km². Not a blind test: 21 of the 26 labels were found by earlier
model versions, and the model, thresholds and filters were tuned here. Four labels without LiDAR
signature were excluded after the run (all among the misses).

| Labels | Model | AUPRC | recall @0.7 | FP @0.7 |
|---|---|---|---|---|
| All 26 | Production chain | 0.56 | 20/26 | 19 |
| 22 kept | Production chain | 0.66 | 20/22 | 19 |
| 22 kept | Single-channel core (trained on 13 of them) | 0.68 | 16/22 | 6 |
| 22 kept | Single-channel core retrained without Catane (2 runs) | 0.16 · 0.28 | 17/22 · 5/22 | 275 · 13 |

Removing Catane from training cuts the core's AUPRC from 0.68 to 0.16–0.28. The table merges
detections closer than 80 m; the scanner lists them separately and finds 21/26 labels (81%), plus 19
detections outside the labels (Figure 4).

![Figure 4. Catane labels at the operating point.](assets/figs/fig4_catane_benchmark.png)

**Figure 4.** Catane labels at the operating point: 21 detected (green), 1 missed (red), 4 excluded (grey).

![Figure 4b. Grad-CAM on the excluded mounds and on the missed one.](assets/figs/fig4b_excluded_gradcam.png)

**Figure 4b.** Grad-CAM on the 4 excluded no-signature labels and on the one faint real mound missed,
with the reason for each cut.

### 6.3 Blind tests

| Test | Area | Result |
|---|---|---|
| Block with mounds | Dolj–Olt plain, 16 km² | 5/6 mounds found (95% CI 44–97%), no other detections |
| Block without certain mounds | Mehedinți, 16 km² | no detections |
| Review of detections | Gorj, hilly county | 12/40 judged mounds = 30% (18–45%) |

In the Dolj–Olt block two readers marked the relief separately before the scan. Five mounds were marked by both, and
the detector found all five. A sixth, marked by one reader and agreed on afterwards, was missed. Six more places stayed
uncertain and are not counted. One of the six mounds was among the candidates used to fit the mimic filters.

In Gorj, 40 detections were mixed with 40 candidates rejected just below the threshold, and the author marked them
without scores. 5 of the 12 mounds among the detections were clear or moderate, the rest faint. 4 of the 40 rejected
candidates were mounds too, 3 of them clear.

That review led to the known barrow cemetery of Milostea (Vâlcea, RAN 173105.01), where the author then marked 20 mounds:
the detector had found 3 of them (15%, 5–36%).

### 6.4 Tumuli of the national repertory (RAN)

52 registered tumuli with a usable position (Dolj 31, Mehedinți 11, Caraș-Severin 10), none of them among the
41 of section 6.1. The relief was judged by one reader before the detector's output was read; no
archaeologist has checked it. Detection within 30 m:

| Relief at the registered point | Tumuli | Detected |
|---|---|---|
| Clear mound | 25 | **23** (92%, 95% CI 75–98%) |
| Faint | 11 | 1 |
| None | 12 | 1 |
| No LiDAR data | 4 | – |

15 of the 25 clear mounds were in the training data or in the Catane development area. Of the other 10, 8 were detected
(80%, 49–94%); two of these 10 were among the candidates used to fit the mimic filters. Detections elsewhere in the
scanned windows were not reviewed, so this measures recall, not precision.

## 7. Generalization to foreign mounds

The production CNN on foreign mounds (public LiDAR, OSM catalogues; AUROC with 95% CI, recall at 0.5):

| Set | Morphology | Resolution | AUROC | recall |
|---|---|---|---|---|
| UK, Salisbury Plain | ditch-ring barrows | 1 m | 0.644 (0.55–0.74) | 10/60 = 17% |
| NL, Veluwe/Drenthe | domes under forest | 0.5 m | 0.617 (0.51–0.72) | 8/59 = 14% |
| PL, kurgans | domes on open fields | 1 m | 0.709 (0.61–0.81) | 16/60 = 27% |

The full chain (with the filters) keeps only 6/55 Polish kurgans (11%), with 1/49 false alarms. Transfer is
partial and the intervals overlap. Clear kurgans score like home mounds (0.89–0.99); where
the relief is still visible (≥ 0.35 m), 14/32 Polish kurgans are recognized. Other morphologies require
local data.

![Figure 5. Polish kurgans: detected (green), missed with signature (red), no signature (grey).](assets/figs/fig5_pl_kurgans.png)

**Figure 5.** Green = detected; red = missed despite a LiDAR signature (a real failure); grey = no
signature (ploughed-out kurgan). CNN = recognition score; relief = the signature at the point.

## 8. Limitations

- Recall on the official register: 37% (50% with visible relief) — a prospection aid, not an inventory.
- Borderline scores depend slightly on the size of the scanned area (1 of 30 mounds changed side between
  1 km and 3 km squares).
- The blind tests are small: 6 mounds in the plain and 40 reviewed detections in one hilly county.
- Misses clear mounds in dense groups: 3 of 20 found at Milostea.
- Benefit of the Danish positives not yet demonstrated.
- Very small mounds (<~15 m) are under-detected; precision collapses at ≥2–5 m resolution.
- Near-perfect mimics remain false positives; topographic openness, spatial priors and multispectral
  data do not separate them.
- Class imbalance (Danish vs Romanian).
- Filters calibrated for plains; they require recalibration for hills or another country.
- Precision in the plains is not yet a number: it needs a blind review of detections there, with a second evaluator.

## 9. Reproducibility and next steps

Code in this repository. Test LiDAR: Environment Agency (UK), PDOK AHN (NL), GUGiK (PL). Next steps:
(1) larger blind tests in the plains, labelled before scanning; (2) field survey of a sample of candidates;
(3) an archaeologist as blind evaluator; (4) a head-to-head benchmark against the best kurgan method in the
literature, if Hungarian LiDAR can be obtained; (5) small-mound positives and more Romanian positives.

## Acknowledgements

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice.

## 10. References

- Hesse, R. (2010). LiDAR-derived Local Relief Models – a new tool for archaeological prospection. *Archaeological Prospection* 17(2):67–72. doi:10.1002/arp.374
- Mahalanobis, P.C. (1936). On the generalised distance in statistics. *Proceedings of the National Institute of Sciences of India* 2(1):49–55.
- Nachbar, F., Stolz, W., Merkle, T., et al. (1994). The ABCD rule of dermatoscopy. High prospective value in the diagnosis of doubtful melanocytic skin lesions. *Journal of the American Academy of Dermatology* 30(4):551–559. doi:10.1016/S0190-9622(94)70061-3
- Niculiță, M. (2020). Geomorphometric Methods for Burial Mound Recognition and Extraction from High-Resolution LiDAR DEMs. *Sensors* 20(4):1192. doi:10.3390/s20041192
- Selvaraju, R.R., Cogswell, M., Das, A., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proc. IEEE International Conference on Computer Vision (ICCV)*:618–626.
- Yang, H. (2025). Segmenting ancient cemeteries under forests using synthesized LiDAR-derived data and deep convolutional neural network. *npj Heritage Science*. doi:10.1038/s40494-025-01798-5

---

*Tools and experiments: AI coding agent, under the author's direction and verification. The agent was also the second
reader of the Dolj–Olt block (6.3) and the reader of the relief in 6.4.*
