# Object-centric learning with developmental constraints (STEVE)
Index number: 258272V

## Phase 1: Task 1 (STEVE on MOVi-A)
STEVE (Singh et al., 2022), authors' code (https://github.com/singhgautam/steve, `evaluate` branch), trained from scratch and tested on MOVi-A with 64x64 input.

| Dataset | Input | Test videos | FG-ARI |
|---|---|---|---|
| MOVi-A | 64x64 | 100 | 55.64 |

FG-ARI is on a 0-100 scale, background excluded, single seed, computed with the authors' `eval_fgari_video.py` on the last checkpoint (epoch 163). Training: STEVE defaults (11 slots), 1000 MOVi-A train videos (700 used for training by the loader), batch 24, about 38,000 steps on Kaggle 2x T4 (about 6.6 h).
Files: `steve_movi_a_phase1.ipynb`, `steve_movi_a_phase1.log`.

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
- Authors' `train.py` and architecture, 64x64 input, 9 slots (largest number of objects in one frame among the train/val videos is 8, plus background), 3-frame clips, batch 24, authors' learning-rate, warmup (30,000 steps) and temperature schedules.
- 61 videos for training and 11 for validation (loader split changed from 70/15/15 to 85/15 so that no train/val video is left unused). 1,411 training clips; one logged "epoch" repeats the clips 4 times (235 steps).
- 162 epochs, about 38,000 steps, Kaggle 2x T4, about 5.7 h.
- Note: the lowest validation loss was reached at epoch 43 (1062.8). Afterwards the validation loss rose to about 1,400 while the training loss kept falling (to about 450), which suggests overfitting to the small training set. The result above uses the last checkpoint, as planned before testing.

### Files
`steve_davis_phase2.ipynb` (full code), `steve_davis_phase2.log` (complete log), `davis_phase2_results.json`, `davis_split.json`, `samples/`.

### How to reproduce
1. Download `DAVIS-2017-Unsupervised-trainval-480p.zip` from https://davischallenge.org/davis2017/code.html and upload it to Kaggle as a dataset (here: `davis2017-unsup`), or let the notebook download it.
2. Create a Kaggle notebook with GPU T4 x2, Internet on, and the dataset attached. Import `steve_davis_phase2.ipynb`.
3. Save Version > Save & Run All (Commit). The run takes about 6 h.

## Notes
- Phase 1 result: an earlier shorter run (shortened warmup, about 10,000 steps) gave FG-ARI 0.285, so the model had not yet learned to separate objects.
- Phase 3 (blur and greyscale, Tasks 2.b and 3) is not part of this submission.
