# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

UAV (drone) fire/smoke detection ablation study using YOLO11n (Ultralytics). The core experiment compares a baseline YOLO11n against a CBAM attention-augmented variant to measure improvement on a 2-class (fire, smoke) aerial dataset.

## Commands

**Run the full ablation study (both baseline + CBAM runs sequentially):**
```powershell
python run_ablation_study.py
```

**Run a single training experiment (CBAM architecture only):**
```powershell
python train_ablation.py
```

**Prerequisite — Weights & Biases login:**
```powershell
wandb login
```

## Architecture

### Key Files

| File | Purpose |
|---|---|
| `run_ablation_study.py` | Orchestrates sequential runs via a `CONFIGS` registry — add new variants here |
| `train_ablation.py` | Single standalone training run with fully annotated hyperparameters |
| `yolo11n-custom.yaml` | YOLO11n + CBAM attention module injected at Layer 9 |
| `yolo11n.pt` | Pretrained baseline weights (transfer learning source) |
| `yolo26n.pt` | Alternative pretrained model |
| `Original_training_result/` | Full 250-epoch training artifacts and best/epoch checkpoints |

### Custom Architecture (`yolo11n-custom.yaml`)

CBAM is surgically inserted between the final backbone C3k2 (Layer 8) and SPPF. This causes a one-index shift in all subsequent layers:

```
Layer 8:  C3k2  (original backbone terminus)
Layer 9:  CBAM  ← injected (channel + spatial attention)
Layer 10: SPPF  (was Layer 9 in vanilla YOLO11n)
Layer 11: C2PSA (was Layer 10)
```

The head's `from` references (specifically the concat at Layer 22 that previously pointed to Layer 10) are updated to point to Layer 11 to account for this shift.

### Experiment Registry Pattern (`run_ablation_study.py`)

New architectural variants are added only to the `CONFIGS` list — no other code changes needed. Each config specifies:
- `model_init`: either a `.pt` checkpoint (pretrained) or a `.yaml` (custom arch)
- `load_weights`: if using a `.yaml`, specify the `.pt` to transfer backbone/head weights from; CBAM layers stay randomly initialized

### Dataset

Located at `D:\drone\transfer learning\data\dataset.yaml` — 2 classes, UAV aerial imagery.

## Tuned Hyperparameters

These values are manually tuned for the fire/smoke domain and should not be changed casually:

- `cls=1.0` — doubled from YOLO default (0.5) to force fire-vs-background discrimination
- `flipud=0.0` — fire does not appear upside down in aerial imagery
- `mixup=0.1` — helps distinguish fire glow from lamp/reflective surfaces
- `erasing=0.1` — forces detection from partial fire cues (smoke occlusion)
- `batch=12` — tuned for ~7 GB VRAM; `workers=8` matches NVMe throughput (~1.6 GB/s)
- `nbs=64` — nominal batch size for loss normalization; keeps gradients stable across runs
- `label_smoothing=0.01` — handles ambiguous fire/smoke boundary cases
- `cos_lr=True` with `lrf=0.1` — final LR = 0.001, smoother late-stage convergence

## W&B Tracking

All runs log to the `drone_fire_experiments` project. Run names:
- `baseline_uav_run` — vanilla YOLO11n
- `cbam_attention_uav_run` — CBAM-augmented variant
- `arch_ablation_<timestamp>` — from `train_ablation.py`
