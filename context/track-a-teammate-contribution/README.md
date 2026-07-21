# Track A — a teammate's contribution (not my work)

**This code was written by a teammate, not by me.** It's included here only so the top-level
README's results (person-only retraining, the pruning tradeoff, the AP numbers) have the full
system behind them instead of floating numbers with no source. Everything in the top-level
repo — the deployment pipeline, the dashboard, the profiling, the AP re-measurement, the
bugfixes — is my own work; this folder is not.

## What this covers

The team split the project into two halves: retraining/pruning a TinyYOLOv2 checkpoint for a
single "person" class (this folder), and deploying/optimizing that checkpoint for real-time
inference on a Jetson Nano (the rest of this repository). This folder's code:

- `person.py` → `aug.py` → `moredata.py`: a progressive finetuning chain, each stage building
  on the previous checkpoint and unfreezing one more layer — first just the detection head,
  then adding geometric augmentation (flip/translate/scale/rotate), then adding a second VOC
  year's worth of training data.
- `pruning.py` + `utils/prune.py`: iterative structured pruning via a global BatchNorm-gamma
  importance threshold with L1 sparsity regularization during retraining ("Network Slimming"),
  five rounds of prune-then-finetune.
- `tinyyolov2.py` / `tinyyolov2_pruned.py`: the original, fixed-architecture model definition
  this training pipeline was built against (superseded, on the deployment side, by the
  shape-generalized version in the top-level `tinyyolov2.py`).

`utils/dataloader.py`, `utils/augment.py`, `utils/baseline.py`, `utils/bench.py`,
`utils/moredata.py`, `utils/reporting.py`, `utils/sanity.py`, `utils/train_utils.py` are
supporting infrastructure for the above. Files that are identical to ones already in the
top-level `utils/` (`ap.py`, `loss.py`, `yolo.py`, `camera.py`, `viz.py`) aren't duplicated here.

## Results this produced

- Progressive retraining beat the 20-class off-the-shelf baseline on the person class alone
  (0.6845 vs. 0.677 AP), despite starting from a strict subset of its training signal.
- The pruning run held accuracy essentially flat (0.675-0.681 AP) from 13.74M down to 7.09M
  parameters — see `plots/pruning_curve_007_md.png` and the top-level README's pruning tradeoff
  section, where I re-measured AP and inference time against the actual, real hardware.

Checkpoints (the trained `.pt` weight files) aren't included — large binaries, and not mine to
redistribute.
