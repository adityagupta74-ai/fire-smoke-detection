# 🔥 Fire & Smoke Detection — YOLO Ablation Study & Edge Deployment

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1+cu121-orange?logo=pytorch)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.23-brightgreen)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Real-time fire and smoke detection system trained and benchmarked across three YOLO architectures — **YOLOv8n**, **YOLOv11n**, and **YOLO26n** — with custom CBAM architecture modifications, full ablation studies, and deployment on edge hardware (Raspberry Pi & Jetson Nano).

---

## 📌 Overview

Early detection of fire and smoke is critical for preventing large-scale damage in indoor, outdoor, and industrial environments. This project focuses on:

- Training and comparing multiple lightweight YOLO models on a curated fire-and-smoke dataset
- Maximising mAP@50 under diverse lighting, environmental, and background conditions
- Studying the effect of CBAM (Convolutional Block Attention Module) on detection accuracy
- Minimising inference latency for real-world on-device deployment

> **Best result:** YOLOv11n achieved **mAP@50 = 0.900** (epoch 240).
> YOLOv8n improved from **0.78 → 0.892 mAP@50** through hard-negative mining and dataset refinement.

---

## 📊 Model Comparison (Ablation Study)

| Model | Best mAP@50 | mAP@50-95 | Precision | Recall | Best Epoch |
|-------|:-----------:|:---------:|:---------:|:------:|:----------:|
| **YOLOv11n** | **0.900** | 0.553 | 0.871 | 0.832 | 240 |
| YOLOv8n | 0.892 | 0.535 | 0.863 | 0.828 | 238 |
| YOLO26n | 0.891 | **0.605** | 0.869 | 0.819 | 225 |

> All three models trained on the same dataset for 250 epochs with identical hyperparameters.
> YOLO26n achieves the highest mAP@50-95, indicating better localisation accuracy at stricter IoU thresholds.

---

## ⚙️ Training Configuration

All models trained with identical hyperparameters:

| Parameter | Value |
|-----------|-------|
| Epochs | 250 |
| Image Size | 1280 × 1280 |
| Batch Size | 12 |
| Optimizer | SGD |
| Learning Rate (lr0) | 0.01 |
| LR Schedule | Cosine annealing (`lrf=0.1`) |
| Momentum | 0.937 |
| Weight Decay | 0.0005 |
| Warmup Epochs | 5 |
| IoU Threshold | 0.7 |
| Seed | 42 (deterministic) |
| Mixed Precision | AMP enabled |
| Device | GPU (CUDA 12.1) |
| Patience (early stop) | 30 epochs |

**Augmentations applied:**

| Augmentation | Value |
|-------------|-------|
| Mosaic | 1.0 |
| Mixup | 0.1 |
| Copy-Paste | 0.1 |
| Auto Augment | RandAugment |
| Random Erasing | 0.1 |
| Horizontal Flip | 0.5 |
| HSV (H/S/V) | 0.015 / 0.7 / 0.4 |
| Rotation | ±5° |
| Scale | 0.5 |
| Close Mosaic (last N epochs) | 15 |

---

## 🧪 Out-of-Distribution (OOD) Video Testing

Models were tested on real-world drone footage **not seen during training** to evaluate generalisation. All videos are challenging, real-world fire and smoke scenarios.

| Video | Frames | FPS | Detections | Fire Frames | Smoke Frames | Avg Fire Conf | Avg Smoke Conf |
|-------|:------:|:---:|:----------:|:-----------:|:------------:|:-------------:|:--------------:|
| 4K Forest Fire Controlled Burn (480P) | 500 | 21.16 | 2,297 | 98.8% | 84.0% | 0.501 | 0.450 |
| Cyprus Wildfire Documentary (720P) | 3,673 | 24.49 | 15,230 | 80.2% | 93.3% | 0.520 | 0.616 |
| Teifi Valley Forest Fire (480P) | 3,222 | 32.15 | 4,539 | 0.0% | **100.0%** | — | 0.548 |
| Chiang Mai Forest Fires (720P) | 1,920 | 28.65 | 3,445 | 70.2% | 20.4% | 0.449 | 0.569 |
| Nighttime Wildfire Drone (480P) | 10,848 | 29.27 | 49,547 | 62.9% | 49.6% | 0.509 | 0.498 |

> The Teifi Valley video contains dense smoke with no visible flames — the model correctly detected only smoke (100% smoke frame coverage), demonstrating strong class-level discrimination.
> Full per-frame results: `test_results/ood_test_summary.csv`

---

## ⚙️ Architecture Modifications (CBAM)

Custom experiments with **CBAM (Convolutional Block Attention Module)** were conducted to evaluate the effect of channel and spatial attention on fire/smoke detection. Scripts in `scripts/architecture_mod/`:

| Script | Description |
|--------|-------------|
| `run_cbam_only.py` | Runs CBAM-only modification on YOLOv11n backbone |
| `run_ablation_study.py` | Full ablation across architectural variants |
| `yolo11n-custom.yaml` | Custom model config used for architecture experiments |

---

## 🗂️ Repository Structure

```
fire-smoke-detection/
├── weights/                          # Pretrained base weights
│   ├── yolov8n.pt
│   ├── yolo26n.pt
│   └── yolo11n.pt
│
├── scripts/
│   ├── ablation/                     # Ablation study training scripts
│   │   ├── yolov8n/
│   │   │   └── train_ablation.py
│   │   ├── yolo26n/
│   │   │   ├── train_ablation.py
│   │   │   └── resume_training.py
│   │   └── yolo11n/
│   │       └── train_ablation.py
│   ├── original/                     # Baseline DFire dataset training
│   │   ├── yolo26n/
│   │   │   ├── train_dfire.py
│   │   │   └── conf.yaml
│   │   └── yolo11n/
│   │       ├── train_dfire.py
│   │       └── conf.yaml
│   └── architecture_mod/             # CBAM attention experiments
│       ├── run_ablation_study.py
│       ├── run_cbam_only.py
│       └── yolo11n-custom.yaml
│
├── results/
│   ├── ablation/                     # Per-model ablation outputs
│   │   ├── yolov8n/
│   │   ├── yolo26n/
│   │   └── yolo11n/
│   └── original/                     # DFire baseline outputs
│       ├── yolov8n/
│       ├── yolo26n/
│       └── yolo11n/
│
├── test_results/
│   ├── ood_test_summary.csv
│   └── videos/
│
├── requirements.txt
└── .gitignore
```

Each `results/` subfolder contains:

| File | Description |
|------|-------------|
| `results.csv` | Epoch-by-epoch training metrics |
| `results.png` | Training/validation curves |
| `BoxF1_curve.png` | F1 vs confidence threshold |
| `BoxP_curve.png` | Precision vs confidence |
| `BoxPR_curve.png` | Precision-Recall curve |
| `BoxR_curve.png` | Recall vs confidence |
| `confusion_matrix.png` | Raw confusion matrix |
| `confusion_matrix_normalized.png` | Normalised confusion matrix |
| `labels.jpg` | Dataset label distribution |
| `train_batch*.jpg` | Sample training predictions |
| `val_batch*_pred.jpg` | Validation predictions vs ground truth |
| `weights/` | `best.pt` and `last.pt` checkpoints |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/fire-smoke-detection.git
cd fire-smoke-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> Requires CUDA 12.1 and a compatible NVIDIA GPU for full training. CPU inference is supported.

### 3. Run ablation training

```bash
# YOLOv8n
python scripts/ablation/yolov8n/train_ablation.py

# YOLOv11n
python scripts/ablation/yolo11n/train_ablation.py

# YOLO26n
python scripts/ablation/yolo26n/train_ablation.py
```

### 4. Resume training from checkpoint
```bash
python scripts/ablation/yolo26n/resume_training.py
```

### 5. Run DFire baseline training
```bash
python scripts/original/yolo26n/train_dfire.py
```

---

## 🔧 Dataset

The training dataset was curated using **Roboflow** and contains annotated fire and smoke images across varied environments and lighting conditions.

**Classes:** `fire`, `smoke`

**Key preprocessing steps:**
- Hard-negative image mining to reduce false positives in challenging backgrounds
- Data augmentation: mosaic, mixup, copy-paste, RandAugment, HSV jitter, random erasing
- Unified dataset (`unified_dataset_02`) combining multiple fire/smoke sources

> The dataset is not included in this repository. Prepare your own via [Roboflow](https://roboflow.com) or use a public fire detection dataset with matching class labels (`fire`, `smoke`).

---

## 📦 Edge Deployment

| Format | Target Hardware | Method |
|--------|----------------|--------|
| PyTorch (.pt) | Workstation / Server | Direct inference |
| ONNX | Cross-platform | `model.export(format='onnx')` |
| TFLite INT8 | Raspberry Pi | Post-training quantisation |
| TFLite INT8 | Jetson Nano | GPU-accelerated inference |

**Conversion pipeline:**
```
PyTorch (.pt) → TensorFlow (.tf) → ONNX / TFLite (INT8)
```

An audio + visual alert triggers upon detection, targeting early fire-warning use cases for indoor and industrial environments.

---

## 📋 Key Dependencies

| Package | Version |
|---------|---------|
| torch | 2.5.1+cu121 |
| ultralytics | 8.4.23 |
| opencv-python | 4.13.0.92 |
| numpy | 2.2.6 |
| onnx | 1.20.1 |
| onnxruntime-gpu | 1.23.2 |
| tensorboard | 2.20.0 |
| seaborn | 0.13.2 |
| matplotlib | 3.10.8 |

Full list: [`requirements.txt`](requirements.txt)

---

## 👤 Author

**Aditya Gupta**
B.Tech — Electronics & Communication Engineering, NIT Silchar

[![LinkedIn](https://img.shields.io/badge/LinkedIn-adityagupta9129-blue?logo=linkedin)](https://linkedin.com/in/adityagupta9129)
[![Email](https://img.shields.io/badge/Email-adityaguptanits74@gmail.com-red?logo=gmail)](mailto:adityaguptanits74@gmail.com)
