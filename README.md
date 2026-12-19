# Object-centric learning with developmental constraints (STEVE)

Index number: 258272V

## Phase 1: Task 1 (STEVE on MOVi-A)

STEVE (Singh et al., 2022), authors' code (https://github.com/singhgautam/steve, `evaluate` branch), trained from scratch and tested on MOVi-A with 64x64 input.

| Dataset | Input | Test videos | FG-ARI |
|---|---|---|---|
| MOVi-A | 64x64 | 100 | 55.64 |

FG-ARI is on a 0-100 scale, background excluded, single seed, computed with the authors' `eval_fgari_video.py` on the last checkpoint (epoch 163). Training: STEVE defaults (11 slots), 1000 MOVi-A train videos (700 used for training by the loader), batch 24, about 38,000 steps on Kaggle 2x T4 (about 6.6 h). Files: `steve_movi_a_phase1.ipynb`, `steve_movi_a_phase1.log`.

## Phase 2: Task 2.a (STEVE on DAVIS 2017)

Dataset: DAVIS 2017 unsupervised annotations, 480p, train+val (90 videos). A random 80/20 split of the videos (seed 258272) gives 72 videos for training/validation and 18 test videos (listed in `davis_split.json`). Frames and masks are resized to 64x64 (masks with nearest neighbour). The test videos are never used for training or checkpoint selection.

### Results (test set, 18 videos, last checkpoint, epoch 162)

| Metric | STEVE | Baseline: all pixels in one slot |
|---|---|---|
| FG-ARI (all 201 clips) | 5.68 | 17.91 |
| FG-ARI (165 clips with 2+ objects) | 6.92 | 0.00 |
| mBO (2,838 ground-truth masks) | 13.44 | 4.77 |

Metrics: FG-ARI is computed per 6-frame clip over the ground-truth foreground pixels and averaged over clips. mBO matches every ground-truth object mask in a frame to the predicted slot mask with the highest IoU and averages over all ground-truth masks. 36 of the 201 clips contain only one object. For such clips a model that puts everything in one slot gets FG-ARI = 100, which is why the one-slot baseline is reported.

The model does not segment the DAVIS objects reliably: its overall FG-ARI is below the one-slot baseline, and only slightly above 0 on clips with several objects. mBO is above the baseline, but mBO also rises when an image is split into several slots, so it is weak evidence of object discovery. Sample segmentations of 4 randomly chosen test videos (not selected by quality) are in `samples/` (rows: video, ground truth, STEVE slots).

### Training configuration

Authors' `train.py` and architecture, 64x64 input, 9 slots (largest number of objects in one frame among the train/val videos is 8, plus background), 3-frame clips, batch 24, authors' learning-rate, warmup (30,000 steps) and temperature schedules.

61 videos for training and 11 for validation (loader split changed from 70/15/15 to 85/15 so that no train/val video is left unused). 1,411 training clips; one logged "epoch" repeats the clips 4 times (235 steps).

162 epochs, about 38,000 steps, Kaggle 2x T4, about 5.7 h.

Note: the lowest validation loss was reached at epoch 43 (1062.8). Afterwards the validation loss rose to about 1,400 while the training loss kept falling (to about 450), which suggests overfitting to the small training set. The result above uses the last checkpoint, as planned before testing.

### Files

`steve_davis_phase2.ipynb` (full code), `steve_davis_phase2.log` (complete log), `davis_phase2_results.json`, `davis_split.json`, `samples/`.

### How to reproduce

1. Download `DAVIS-2017-Unsupervised-trainval-480p.zip` from https://davischallenge.org/davis2017/code.html and upload it to Kaggle as a dataset (here: `davis2017-unsup`), or let the notebook download it.
2. Create a Kaggle notebook with GPU T4 x2, Internet on, and the dataset attached. Import `steve_davis_phase2.ipynb`.
3. Save Version > Save & Run All (Commit). The run takes about 6 h.

### Notes

Phase 1 note: an earlier shorter run (shortened warmup, about 10,000 steps) gave FG-ARI 0.285, so the model had not yet learned to separate objects.

## Phase 3 - Developmental constraints (Task 2.b and Task 3)

Index number: 258272V (even). All numbers are on the held-out **test videos**, reported as FG-ARI and mBO (both x100).
Phase 3 code: `steve_phase3.ipynb` (DAVIS, `DATASET='davis'`), `steve_phase3_co3d.ipynb` (CO3D, same code with `DATASET='co3d'`), `co3d_prepare.ipynb` (CO3D data preparation).

### What was done
* **Task 2.b (CO3D)**: the second 10 of the 50 CO3D categories (even index): broccoli, cake, car, carrot, cellphone, chair, couch, cup, donut, frisbee. 100 random sequences per category, first 80 train, last 20 test (800 train / 200 test videos). 32 frames per video, stride 2, resized to 64x64. 4 slots.
* **Task 3a**: STEVE trained and tested on blurred videos (Gaussian blur, sigma = 2.0 px on the 64x64 frame).
* **Task 3b**: STEVE trained and tested on blurred greyscale videos (blur, then saturation 0).
* **Task 3c**: the 3a model is fine-tuned in 5 stages. Blur sigma = 2.0 x (1 - i/5) = 1.6, 1.2, 0.8, 0.4, 0.0 and colour fully present. The last stage is sharp colour video. Tested on sharp colour video.
* Segmentation masks (ground truth) are always the original ones. Each model is additionally tested under all three input conditions (sharp / blur / grey+blur).
* The schedule is my own design, inspired by Cai et al. (2026, CATDiet) and Jinsi et al. (2023). It is not a reproduction of their code.

### Results - DAVIS 2017 (18 test videos, 9 slots)

Headline = each model tested on the condition it was trained for (3c: sharp).

| Run | Trained on | Test condition | FG-ARI | mBO |
|---|---|---|---|---|
| Phase 2 STEVE (38000 steps) | sharp | sharp | 5.68 | 13.44 |
| 3a | blur | blur | 7.91 | 15.03 |
| 3b | blur + grey | blur + grey | 11.64 | 19.41 |
| 3c | blur -> sharp, colour | sharp | 8.74 | 15.08 |
| One-slot baseline | - | - | 17.91 | 4.77 |

Cross-condition (FG-ARI / mBO), columns = test condition:

| Run | sharp | blur | grey + blur |
|---|---|---|---|
| 3a | 6.9 / 14.5 | 7.9 / 15.0 | 9.9 / 15.5 |
| 3b | 5.8 / 15.4 | 9.3 / 17.5 | 11.6 / 19.4 |
| 3c | 8.7 / 15.1 | 9.2 / 15.0 | 10.1 / 15.3 |

ARI including background: 3a 1.52, 3b 2.75, 3c 1.69.

### Results - CO3D (200 test videos, 4 slots)

| Run | Trained on | Test condition | FG-ARI | mBO |
|---|---|---|---|---|
| base | sharp | sharp | 3.2 | 50.60 |
| 3a | blur | blur | 6.3 | 49.42 |
| 3b | blur + grey | blur + grey | 2.6 | 40.75 |
| 3c | blur -> sharp, colour | sharp | 3.6 | 51.76 |
| One-slot baseline | - | - | 100 | 22.52 |

Cross-condition (FG-ARI / mBO), columns = test condition:

| Run | sharp | blur | grey + blur |
|---|---|---|---|
| base | 3.2 / 50.6 | 2.9 / 48.5 | 1.1 / 40.4 |
| 3a | 7.6 / 48.0 | 6.3 / 49.4 | 1.8 / 40.8 |
| 3b | 1.9 / 38.6 | 2.8 / 40.1 | 2.6 / 40.8 |
| 3c | 3.6 / 51.8 | 4.4 / 49.9 | 1.6 / 40.8 |

Note: CO3D FG-ARI values are stored with one decimal in `co3d_phase3_results.json`.

ARI including background: base 13.48, 3a 13.63, 3b 10.15, 3c 15.16.

### How to read these numbers (limitations)
* **CO3D has one foreground object per frame.** FG-ARI is therefore degenerate: a one-slot model gets 100. A 4-slot model that splits the object into parts is punished heavily. For CO3D, mBO and ARI including background are more meaningful, and the one-slot mBO (22.52) is the reference.
* **Differences between runs are small.** One seed, 18 (DAVIS) or 200 (CO3D) test videos. Statements such as "3b is best on DAVIS" are trends, not significant results.
* **DAVIS:** training on blurred greyscale input (3b) gave the highest FG-ARI and mBO under its own condition. On CO3D the opposite happened: 3b is clearly lowest. On CO3D, mBO under grey+blur is about 40.4-40.8 for every model, which suggests that value is close to what a trivial partition gives, so it should not be read as good segmentation.
* **3c** is about the same as the sharp base on CO3D (mBO 51.76 vs 50.60) and slightly better than 3a on DAVIS (8.74 vs 6.9 on sharp input). The gain from the gradual schedule is therefore at most small here.
* **Training length is not equal to Phase 2.** Phase 2 used 38000 steps. Phase 3 used about 15000 steps (DAVIS) and about 10000 steps (CO3D) because of the GPU quota, so Phase 2 and Phase 3 DAVIS numbers are not directly comparable. The last checkpoint is used, not the best validation checkpoint.
* The category order (second block of 10 in the alphabetical list of the 50 CO3D v1 categories) is my interpretation of "even index" and has not been confirmed.

### Training configuration

| | DAVIS | CO3D |
|---|---|---|
| Image size | 64x64 | 64x64 |
| Slots | 9 | 4 |
| Train videos | 61 (+11 validation) | 680 (+120 validation) |
| Test videos | 18 | 200 |
| Steps per epoch | 235 | 283 |
| Epochs (base / 3a / 3b) | 64 (about 15000 steps) | 36 (about 10000 steps) |
| 3c fine-tuning | 25 epochs, 5 stages x 5 | 15 epochs, 5 stages x 3 |
| LR warmup = tau steps | 12000 | 8000 |
| LR half life | 98684 | 65789 |
| Batch size | 24 | 24 |
| Seed | 258272 | 258272 |

The full configuration of each run is saved in `davis_phase3_config.json` and `co3d_phase3_config.json`; the metrics are in `davis_phase3_results.json` and `co3d_phase3_results.json`.

### Reproduce
1. **CO3D data (once):** on Kaggle, run `co3d_prepare.ipynb` (CPU, Internet on). It downloads only the needed frames and masks and writes `co3d64/`.
2. **DAVIS:** new Kaggle notebook, import `steve_phase3.ipynb`, add the dataset `davis2017-unsup`, keep `DATASET='davis'`, `RUNS=['3a','3b','3c']`, `STEPS=15000`, `FT_STEPS=6000`. Accelerator GPU T4 x2, Internet on, Save Version -> Save & Run All (Commit). About 6 hours.
3. **CO3D:** import `steve_phase3_co3d.ipynb`, add the output of the preparation notebook as input (`DATASET='co3d'`, `RUNS=['base','3a','3b','3c']`, `STEPS=10000`, `FT_STEPS=4000`). About 6 hours.
4. The notebooks clone the authors' STEVE code (`singhgautam/steve`, branch `evaluate`), patch the data loader to apply the blur / greyscale and run `train.py` and the evaluation.

### Sample segmentations
`samples/` contains the Phase 2 images (`camel.png`, `dancing.png`, `scooter-black.png`, `scooter-gray.png`) and, for Phase 3, the segmentation of four fixed test videos for each run (`davis_<run>_<video>.png`, `co3d_<run>_<video>.png`).
