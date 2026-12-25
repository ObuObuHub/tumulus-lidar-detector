# Detecting burial mounds in Romanian LiDAR

Andrei Chiper-Leferman, December 2026

Ploughing flattens burial mounds (tumuli, kurgans), and many are in no register. We present a detector that finds them
in airborne LiDAR of ploughed land, worn ones included. In two areas of north-east Romania, where it was not trained,
it finds 78% and 77% of the mounds that still rise 1 m or more, the same share as in Dolj, where some of the mounds
were used in training. In most of the country only shaded pictures of coarser terrain models are at hand; there it finds
about half of them.

## Method

![Detection, measurement, classification](assets/figs/fig1_how_it_works.png)

**Figure 1.** The three steps, on 3 × 3 km of Dolj.

The network reads the local relief, the height of each point above its surroundings (Hesse 2010). It learned from 1,959
mounds: 1,500 from the Danish register and 459 from south-west Romania. Of the Romanian ones, 209 are worn mounds that
the detector had missed; we located them on old maps or in the national register (RAN).

Mounds have been detected in LiDAR before (Guyot et al. 2018; Verschoof-van der Vaart and Lambers 2019; Niculiță 2020;
Berganzo-Besga et al. 2021), and old maps have helped to locate them (Sobotkova and Weissova 2020; Brașoveanu et al.
2025). Here the old maps also train the detector.

## Results

| Region | Mounds used in training | Relief | Known mounds from | Found, 1 m or higher today | Found, lower or gone |
|---|---|---|---|---|---|
| Jijia Hills | **none** | 5 m | field survey (Niculiță 2020) | **64 of 82 (78%)** | 5 of 15 |
| Northern Iași, eastern Botoșani | **none** | 1 m | old maps and RAN | **63 of 82 (77%)** | 25 of 123 |
| Dolj | some | 0.5 m | Soviet map | 276 of 357 (77%) | 79 of 209 |

**Table 1.** Mounds found by the detector; 95% confidence intervals 68–86%, 67–85% and 73–81%. A mound is found if the
detector lists a place within 30 m of it, or within 100 m where its position comes from a map or a register. In Dolj,
the network learned from 147 of the 566 mounds and the classification from 275; each mound is scored by a model that
has not seen its 10 km square.

The detector generalises well to ploughed land in Romania where it was not trained, and to coarser relief. In the Jijia
Hills, 50 of the 56 places it lists as probable mounds are in the inventory of Niculiță.

For the same number of detections, ADAF (Čož et al. 2026), a public detector trained on Irish and British barrows,
finds 63 of the 97 mounds of the Jijia Hills, ours 69; farther north, among 177 places each, it finds 73 of the 205 and
ours 77. Both differences are within chance. ADAF ran with its outline model, pixels of 1 m and our limits on slope and width.

Trained without the worn mounds, our detector finds 4 fewer in the Jijia Hills, which is within chance, 7 fewer farther
north and 19 fewer in Dolj.

![All 97 mounds of the Jijia Hills, found and missed](assets/figs/north_east.jpg)

**Figure 2.** The 97 mounds of the Jijia Hills, from the highest to the lowest. Relief rebuilt from the data of
Niculiță (2020), CC BY 4.0.

![Northern Iași and eastern Botoșani: mounds found, missed, and probable mounds in neither source](assets/figs/iasi_botosani.jpg)

**Figure 3.** Northern Iași and eastern Botoșani: the 130 mounds on the old maps, and the 60 probable mounds that are
on no map and not in RAN; a few of these are a building, hedges or banks.

## The rest of Romania

The scanner reads published heights in four counties only: Dolj, Gorj, Mehedinți and Caraș-Severin (LAKI III, 0.5 m). For the
rest of the country, and for the strips 900 m wide that LAKI III was published without, it reads RO-LiDAR GeoQuickView (Hegyi
2026), which shows the terrain models of ANCPI as relief lit from the north-west. The brightness of a point gives the slope of
the ground towards the light, and the heights are worked back from the slopes; shapes wider than some 300 m come from a public
elevation model with 30 m cells. These heights are approximate, as a rule too low: at 5 m, about 0.6 of those measured at 0.5 m.

A coarse terrain model has a grain of its own, which the classification learned at 0.5 m takes for low mounds. At 2 m and 5 m
the places are therefore classified with weights learned again, from 424 of the training mounds and 3,820 other shapes as they
appear in the 5 m pictures. None of the mounds of Dolj in Table 2 was among them.

| LiDAR resolution | Part of Romania | Mounds of | Found | A place listed where there is no mound | The same mounds in the original heights |
|---|---|---|---|---|---|
| 1 m | 11% | Dolj | 81 of 98 (83%) | 1 of 97 | 79 of 98 |
| 1 m, in places 5 m | 15% | Jijia Hills | 39 of 82 (48%) | 0 of 82 | 64 of 82 |
| 2 m, in places 5 m | 22% | Dolj | 20 of 31 (65%) | 1 of 31 | 28 of 31 |
| 3 m | 3% | not tested | | | |
| 5 m | 38% | Dolj | 62 of 131 (47%) | 6 of 131 | 98 of 131 |

**Table 2.** Mounds 1 m or higher today, found in shaded pictures at each resolution and in the original heights (0.5 m in Dolj,
5 m in the Jijia Hills); 95% confidence intervals 74–89%, 37–58%, 47–79% and 39–56%. The mounds are some of those in Table 1,
taken at random where not all were used. "Where there is no mound" are the same points moved by 300–800 m, away from any mapped
mound. The pictures of Dolj used for 1 m are drawn from the 0.5 m model in the same way as those of the 1 m counties.

Outside the four counties the scanner was also tried at 679 points of the national register. It lists a place within 100 m of
121 of them (18%), against 7 of 681 points moved by 300–800 m. At most of the registered points the relief shows no mound: many
are levelled, and some lie 100–200 m from the registered position.

Except at 0.5 m and 1 m, places that read lower than 0.7 m, about 1 m in reality, are left out. Even so, on 72 km² of plain
chosen at random where the relief is at 5 m, the scanner lists 41 places, against 21 on another 72 km² at 0.5 m. Seen one by
one, about one in four of those at 5 m has the shape of a mound; the rest are steps of the terrain model, roads and banks.

## Limits

Detections outside the inventory of Niculiță have not been checked in the field. Levelled mounds cannot be found, low
ones are mostly missed, and those narrower than 16 m are left out. Places on slopes steeper
than 6° are marked apart and are not counted here.

## Acknowledgements

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice.

## Data

Code, weights and terrain: https://github.com/ObuObuHub/tumulus-lidar-detector. The positions of the training mounds
are withheld to protect them from looting. Terrain: © ANCPI (Romania), partly through RO-LiDAR GeoQuickView (Hegyi 2026);
DHM (Denmark); Terrain Tiles (Mapzen; EU-DEM, SRTM). Danish register: *Fund og Fortidsminder*. Old maps: geo-spatial.org, eHarta.

## References

- Berganzo-Besga, I., Orengo, H.A., Lumbreras, F., Carrero-Pazos, M., Fonte, J., Vilas-Estévez, B. (2021). Hybrid MSRM-Based Deep Learning and Multitemporal Sentinel 2-Based Machine Learning Algorithm Detects Near 10k Archaeological Tumuli in North-Western Iberia. *Remote Sensing* 13(20):4181. doi:10.3390/rs13204181
- Brașoveanu, C., Asăndulesei, A., Brunchi, R.-A. (2025). Restoring the barrow landscape of NE Romania: initial reflections. *Journal of Ancient History and Archaeology* 12(1). https://jaha.org.ro/index.php/JAHA/article/view/1224
- Čož, N., Corns, A., Curran, S., Kocev, D., Kokalj, Ž. (2026). Automatic detection of archaeological features from airborne laser scanning data using deep learning: Development and evaluation of the ADAF tool. *Journal of Archaeological Science: Reports* 71:105733. doi:10.1016/j.jasrep.2026.105733
- Guyot, A., Hubert-Moy, L., Lorho, T. (2018). Detecting Neolithic Burial Mounds from LiDAR-Derived Elevation Data Using a Multi-Scale Approach and Machine Learning Techniques. *Remote Sensing* 10(2):225. doi:10.3390/rs10020225
- Hegyi, A. (2026). RO-LiDAR GeoQuickView: A Web Platform for Exploring Public LiDAR-Derived Elevation Data in Romania. arXiv:2606.08876. https://arxiv.org/abs/2606.08876
- Hesse, R. (2010). LiDAR-derived Local Relief Models – a new tool for archaeological prospection. *Archaeological Prospection* 17(2):67–72. doi:10.1002/arp.374
- Niculiță, M. (2020). Geomorphometric Methods for Burial Mound Recognition and Extraction from High-Resolution LiDAR DEMs. *Sensors* 20(4):1192. doi:10.3390/s20041192. Dataset, CC BY 4.0: doi:10.5281/zenodo.3628795
- Sobotkova, A., Weissova, B. (2020). Soviet topographic maps and burial mounds of the Yambol province: digital workflow for mortuary landscape verification. *Archaeological Prospection* 27(3):253–262. doi:10.1002/arp.1769
- Verschoof-van der Vaart, W.B., Lambers, K. (2019). Learning to Look at LiDAR: The Use of R-CNN in the Automated Detection of Archaeological Objects in LiDAR Data from the Netherlands. *Journal of Computer Applications in Archaeology* 2(1):31–40. doi:10.5334/jcaa.32

---

*Tools, map reading and experiments: AI coding agent, under the author's direction and verification.*
