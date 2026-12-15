# Object-centric learning with developmental constraints: Phase 1 (STEVE on MOVi-A)

Index number: 258272V

## Phase 1: Task 1
STEVE (Singh et al., 2022), using the authors' code (https://github.com/singhgautam/steve, `evaluate` branch), trained from scratch and tested on MOVi-A with 64x64 input.

## Result
| Dataset | Input | Test videos | FG-ARI |
|---|---|---|---|
| MOVi-A | 64x64 | 100 | 55.64 |

FG-ARI is on a 0-100 scale, background excluded, single seed. It was computed with the authors' `eval_fgari_video.py` on the last checkpoint (epoch 163), not a checkpoint picked by validation loss. Test videos come from the MOVi-A validation split and were never used for training.

## Training configuration
- Model/architecture: original STEVE defaults (11 slots, slot size 192, 8 decoder blocks, d_model 192)
- Input: 64x64, clips of 3 frames, batch size 24
- Data: first 1000 train videos of MOVi-A (128x128 download, resized to 64x64 by the loader). The authors' loader uses 70% for training (700 videos) and 15% for validation.
- Learning rate, warmup (30,000 steps) and temperature schedule: authors' defaults
- Trained for 163 epochs (about 38,000 steps), fewer than the original 200,000 steps because of compute limits. Training stopped during epoch 164 and the epoch-163 checkpoint was evaluated.
- Hardware: Kaggle, 2x Tesla T4 (DataParallel), about 6.6 hours

## Files
- `steve_movi_a_phase1.ipynb`: the full code (installs dependencies, clones the authors' repo, downloads MOVi-A, trains, evaluates)
- `steve_movi_a_phase1.log`: complete training and evaluation log (final line: FG-ARI MEAN = 55.641)

## How to reproduce
1. Create a Kaggle notebook with GPU (T4 x2) and Internet on.
2. Paste the code from `steve_movi_a_phase1.ipynb` into one cell, then use Save Version > Save & Run All.

## Notes
- An earlier shorter run (shortened warmup, about 10,000 steps) gave FG-ARI 0.285, so the model had not learned to separate objects yet.
- mBO and sample images are not part of Phase 1.
