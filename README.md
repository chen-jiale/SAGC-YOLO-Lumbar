# SAGC-YOLO: Scale-Adaptive Geometric Constraint for Small Object Detection in Lumbar MRI

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-GPL%203.0-green)](LICENSE)

**Official Implementation of the Paper:**
*"SAGC-YOLO: A Scale-Adaptive Geometric Constraint Network for Small and Dense Object Detection in Lumbar MRI"*

</div>

## 📖 Introduction
Lumbar MRI analysis faces two critical challenges: **missing small lesions** (e.g., Schmorl's nodes) and **inaccurate localization of dense vertebrae** (e.g., S1-S5). 

**SAGC-YOLO** introduces a novel **Dual-Track Scale-Adaptive Geometric Constraint** mechanism:
* **Track A (Steep-Cls):** Enhances recall for small/soft targets (Schmorl, HIZ).
* **Track B (Strict-S):** Enforces rigid geometric constraints for dense skeletal structures.

Combined with **High-Resolution Inference (928px)**, our method achieves state-of-the-art performance.

## 🏆 SOTA Performance

We achieved **0.856 mAP@50** on the Lumbar Spine dataset, significantly outperforming the baseline.

| Method | Resolution | mAP@50 | Recall (Schmorl) | Precision (S1) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (YOLOv9) | 640 | 0.822 | 0.553 | 0.696 | 0.776 |
| **SAGC-YOLO (Ours)** | **928** | **0.856** (+3.4%) | **0.750** (+20%) | **0.743** | **0.809** |

## 📂 Dataset Preparation
Please organize your dataset as follows:
```text
datasets/
  └── lumbar/
      ├── images/
      │   ├── train/
      │   ├── val/
      │   └── test/
      └── labels/
          ├── train/
          ├── val/
          └── test/
```

## 🚀 Quick Start
1. Installation
```text
# Clone the repository
git clone [https://github.com/chen-jiale/SAGC-YOLO-Lumbar.git](https://github.com/chen-jiale/SAGC-YOLO-Lumbar.git)
cd SAGC-YOLO-Lumbar

# Install dependencies
pip install -r requirements.txt
```
2. Evaluation (Reproduce SOTA)
To reproduce our best result (mAP 0.856), we use the High-Resolution (928px) inference strategy.

Note: Please download the pretrained best.pt from our Releases page and place it in the root directory.
```text
python val_dual.py \
  --data datasets/lumbar.yaml \
  --weights best.pt \
  --imgsz 928 \
  --conf-thres 0.001 \
  --iou-thres 0.65 \
  --name SAGC_HighRes_Eval
```

3. Training
To train the model with the Dual-Track SAGC Loss and v7.5 Configuration:
```text
python train_dual.py \
  --workers 8 \
  --device 0 \
  --batch 16 \
  --data datasets/lumbar.yaml \
  --imgsz 640 \
  --cfg models/detect/ablation_ema_lsk.yaml \
  --weights '' \
  --name SAGCv7.5_Training \
  --hyp data/hyps/hyp.scratch-high.yaml
```
## 🧩 Architecture Highlights
Dual-Track Loss: Dynamically adjusts IoU constraints based on object scale and class rigidity (Group A vs Group B).

Sequential Attention: LSK (Large Selective Kernel) + EMA (Efficient Multi-Scale Attention) modules inserted into the backbone.

High-Res Strategy: Optimized for 928x928 input to capture minute anatomical details without losing global context.

## 🔗 Citation
If you find this project useful for your research, please consider citing our paper:
(Coming Soon...)

## 🤝 Acknowledgement
This code is built upon the excellent YOLOv9 repository.
