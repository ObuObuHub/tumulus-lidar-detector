# Detecting burial mounds in Romanian LiDAR

Andrei Chiper-Leferman, December 2026

Ploughing flattens burial mounds (tumuli, kurgans), and many are in no register. We present a detector that finds them
in airborne LiDAR of ploughed land, worn ones included. In two areas of north-east Romania, where it was not trained,
it finds 78% and 77% of the mounds that still rise 1 m or more, the same share as in the region of training.

## Method

![Detection, measurement, classification](assets/figs/fig1_how_it_works.png)

**Figure 1.** The three steps, on 3 × 3 km of Dolj.

The network reads the local relief, the height of each point above its surroundings (Hesse 2010). It learned from 1,959
mounds: 1,500 from the Danish register and 459 from south-west Romania. Of the Romanian ones, 209 are worn mounds that
the detector had missed; we located them on old maps or in the national register (RAN) and recognised them on the
relief. No mound is simulated.

Mounds have been detected in LiDAR before (Guyot et al. 2018; Verschoof-van der Vaart and Lambers 2019; Niculiță 2020;
Berganzo-Besga et al. 2021), and old maps have helped to locate them (Sobotkova and Weissova 2020; Brașoveanu et al.
2025). Here the old maps also train the detector.

## Results

| Region | Trained there | Relief | Known mounds from | Found, 1 m or higher today | Found, lower or gone |
|---|---|---|---|---|---|
| Jijia Hills | **no** | 5 m | field survey (Niculiță 2020) | **64 of 82 (78%)** | 5 of 15 |
| Northern Iași, eastern Botoșani | **no** | 1 m | old maps and RAN | **63 of 82 (77%)** | 25 of 123 |
| Dolj | yes | 0.5 m | Soviet map | 276 of 357 (77%) | 79 of 209 |

**Table 1.** Mounds found by the detector; 95% confidence intervals 68–86%, 67–85% and 73–81%. A mound is found if the
detector lists a place within 30 m of it, or within 100 m where its position comes from a map or a register. In Dolj,
each place is scored by a model that has not seen its 10 km square.

The detector generalises well to ploughed land in Romania where it was not trained, and to coarser relief. In the Jijia
Hills, 50 of the 56 places it lists as probable mounds are in the inventory of Niculiță. It does not work in the
Netherlands and Poland, where it finds 14 of 136 mounds.

For the same number of detections, ADAF (Čož et al. 2026), a public detector trained on Irish and British barrows,
finds 62 of the 97 mounds of the Jijia Hills and 65 of the 205 farther north; ours finds 69 and 88.

Trained without the worn mounds, our detector finds 4 fewer in the Jijia Hills, which is within chance, 7 fewer farther
north and 19 fewer in Dolj.

![All 97 mounds of the Jijia Hills, found and missed](assets/figs/north_east.jpg)

**Figure 2.** The 97 mounds of the Jijia Hills, from the highest to the lowest. Relief rebuilt from the data of
Niculiță (2020), CC BY 4.0.

![Northern Iași and eastern Botoșani: mounds found, missed, and probable mounds in neither source](assets/figs/iasi_botosani.jpg)

**Figure 3.** Northern Iași and eastern Botoșani: the 130 mounds on the old maps, and the 60 probable mounds that are
on no map and not in RAN; a few of these are a building, hedges or banks.

## Limits

Detections outside the inventory of Niculiță have not been checked in the field. Levelled mounds cannot be found, low
ones are mostly missed, and those narrower than 16 m are left out.

## Acknowledgements

Special thanks to **Dr. Alexandru Hegyi** and **Dr. Mehdi Nourelahi** for their guidance and advice, and to Dr. Mihai
Niculiță for publishing the Jijia data.

## Data

Code, weights and terrain: https://github.com/ObuObuHub/tumulus-lidar-detector. The positions of the training mounds
are withheld to protect them from looting. Terrain: © ANCPI (Romania), DHM (Denmark), AHN (Netherlands), GUGiK
(Poland). Danish register: *Fund og Fortidsminder*. Old maps: geo-spatial.org, eHarta. Dutch and Polish mounds: ©
OpenStreetMap contributors.

## References

- Berganzo-Besga, I., Orengo, H.A., Lumbreras, F., Carrero-Pazos, M., Fonte, J., Vilas-Estévez, B. (2021). Hybrid MSRM-Based Deep Learning and Multitemporal Sentinel 2-Based Machine Learning Algorithm Detects Near 10k Archaeological Tumuli in North-Western Iberia. *Remote Sensing* 13(20):4181. doi:10.3390/rs13204181
- Brașoveanu, C., Asăndulesei, A., Brunchi, R.-A. (2025). Restoring the barrow landscape of NE Romania: initial reflections. *Journal of Ancient History and Archaeology* 12(1). https://jaha.org.ro/index.php/JAHA/article/view/1224
- Čož, N., Corns, A., Curran, S., Kocev, D., Kokalj, Ž. (2026). Automatic detection of archaeological features from airborne laser scanning data using deep learning: Development and evaluation of the ADAF tool. *Journal of Archaeological Science: Reports* 71:105733. doi:10.1016/j.jasrep.2026.105733
- Guyot, A., Hubert-Moy, L., Lorho, T. (2018). Detecting Neolithic Burial Mounds from LiDAR-Derived Elevation Data Using a Multi-Scale Approach and Machine Learning Techniques. *Remote Sensing* 10(2):225. doi:10.3390/rs10020225
- Hesse, R. (2010). LiDAR-derived Local Relief Models – a new tool for archaeological prospection. *Archaeological Prospection* 17(2):67–72. doi:10.1002/arp.374
- Niculiță, M. (2020). Geomorphometric Methods for Burial Mound Recognition and Extraction from High-Resolution LiDAR DEMs. *Sensors* 20(4):1192. doi:10.3390/s20041192. Dataset, CC BY 4.0: doi:10.5281/zenodo.3628795
- Sobotkova, A., Weissova, B. (2020). Soviet topographic maps and burial mounds of the Yambol province: digital workflow for mortuary landscape verification. *Archaeological Prospection* 27(3):253–262. doi:10.1002/arp.1769
- Verschoof-van der Vaart, W.B., Lambers, K. (2019). Learning to Look at LiDAR: The Use of R-CNN in the Automated Detection of Archaeological Objects in LiDAR Data from the Netherlands. *Journal of Computer Applications in Archaeology* 2(1):31–40. doi:10.5334/jcaa.32

---

*Tools, map reading and experiments: AI coding agent, under the author's direction and verification.*
