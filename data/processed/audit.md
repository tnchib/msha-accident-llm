# MSHA data audit

Source: `Accidents.zip` (MSHA Accident Injuries Data Set, downloaded 22 November 2026)  
Target: `CLASSIFICATION`

- Raw rows: 276,013
- Rows from 2011 onward: 115,755 (dropped 160,258 older/undated)
- Dropped 0 rows with missing/invalid label
- Dropped 262 rows with narrative < 20 chars
- Removed 918 duplicate narratives (24 distinct texts had conflicting labels and were dropped entirely)
- Split: train 2011–2020, val [2021, 2022], test 2023+
- Merged 8 rare classes (< 300 train examples) and 0 classes unseen in train into OTHER
  - Merged: ALL OTHER OCCUPATIONAL ILLNESSES (171); EXPLOSIVES AND BREAKING AGENTS (75); IMPOUNDMENT (30); INUNDATION (154); NONPOWERED HAULAGE (158); OCCUPATIONAL SKIN DISEASES (95); POISONING (TOXIC MATERIALS) (56); RESPIRATORY CONDITIONS (TOXIC AGENTS) (12)

## Split sizes

| split | rows |
|---|---|
| train (capped) | 38,096 |
| train_full | 80,607 |
| val | 11,579 |
| test | 22,389 |

## Class distribution (20 classes)

| label                                 |   train_full |   train |   val |   test |   test_% |
|:--------------------------------------|-------------:|--------:|------:|-------:|---------:|
| HANDLING OF MATERIALS                 |        24494 |    4000 |  3372 |   6711 |     30   |
| SLIP OR FALL OF PERSON                |        14269 |    4000 |  2054 |   4035 |     18   |
| HANDTOOLS (NONPOWERED)                |         8579 |    4000 |  1228 |   2343 |     10.5 |
| MACHINERY                             |         7138 |    4000 |  1289 |   2475 |     11.1 |
| FALL OF ROOF OR BACK                  |         6469 |    4000 |   703 |   1264 |      5.6 |
| POWERED HAULAGE                       |         5562 |    4000 |   919 |   1793 |      8   |
| OTHER                                 |         3340 |    3340 |   595 |   1019 |      4.6 |
| HOISTING                              |         1982 |    1982 |   285 |    493 |      2.2 |
| DISORDERS (REPEATED TRAUMA)           |         1853 |    1853 |   218 |    400 |      1.8 |
| STEPPING OR KNEELING ON OBJECT        |         1231 |    1231 |   167 |    310 |      1.4 |
| DUST DISEASE OF LUNGS                 |          955 |     955 |    52 |    106 |      0.5 |
| FIRE                                  |          844 |     844 |   168 |    354 |      1.6 |
| STRIKING OR BUMPING                   |          800 |     800 |   113 |    220 |      1   |
| FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL |          743 |     743 |    82 |    131 |      0.6 |
| ELECTRICAL                            |          473 |     473 |    55 |    142 |      0.6 |
| ENTRAPMENT                            |          433 |     433 |    71 |    120 |      0.5 |
| DISORDERS (PHYSICAL AGENTS)           |          372 |     372 |    64 |    152 |      0.7 |
| EXPLODING VESSELS UNDER PRESSURE      |          372 |     372 |    71 |    157 |      0.7 |
| IGNITION OR EXPLOSION OF GAS OR DUST  |          357 |     357 |    31 |     47 |      0.2 |
| FALLING/SLIDING/ROLLING MATERIALS     |          341 |     341 |    42 |    117 |      0.5 |

## Narrative length

- chars: mean 204, median 194, 95th pct 368, max 384
- words: mean 36, 95th pct 66 (~1.3 tokens/word -> max_len 128 tokens covers almost all)
- Narratives longer than the documented 384-char limit: 0.0%

## Rows per year

split  test  train   val
year                    
2011      0  10960     0
2012      0   9955     0
2013      0   9462     0
2014      0   9303     0
2015      0   8117     0
2016      0   6985     0
2017      0   6905     0
2018      0   6801     0
2019      0   6764     0
2020      0   5355     0
2021      0      0  5645
2022      0      0  5934
2023   6025      0     0
2024   5908      0     0
2025   5553      0     0
2026   4903      0     0

## Example narratives

- **DISORDERS (PHYSICAL AGENTS)**: Employee had been in the sun for 8+ hours on day off (7-29-20) experiencing sunburn and dehydration. On first shift back 7-30-20, Employee was lubing a shovel when Employee became hot and had heat ill
- **DISORDERS (REPEATED TRAUMA)**: EE is enrolled in the hearing conservation program. The 2014 hearing test indicated a 29.3 db shift (age corrected) to the right ear. The Audiology review on 5-20-14 indicates that this may be work re
- **DUST DISEASE OF LUNGS**: Employer received a notification on 7/30/14 that the employee had a diagnosis of pneumoconiosis on 4/16/14. Individual was last employed at the mine on 5/27/13.
- **ELECTRICAL**: Employee received a flash burn to ee face while working on a battery jack lift pin.
- **ENTRAPMENT**: Employee was trapped in the Step 3 freight elevator at the concentrator around 9:45pm. MSHA was notified at 10:11pm. The elevator company responded and the employee was freed at approximately 11:20pm.
- **EXPLODING VESSELS UNDER PRESSURE**: As the crew was tripping out of a drill hole, while disconnecting the drill steel, the pipe that was under pressure kicked out and hit the helper in the hard hat and knocked him to the ground.
- **FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL**: While moving hoses out of the way of excavator on shaft bottom, was struck by rib material, resulting in concussion to employee.
- **FALL OF ROOF OR BACK**: A roof fall occurred in the 3B7 panel at cross cut #12-13 in entry #6. The dimensions measured approximately 10' in height, 18' wide and 32' in length.