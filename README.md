# Evaluating Object Detection on Hyperspectral Images Reconstructed from RGB Images

Official codebase for the two-stage evaluation framework bridging deep **RGB-to-HSI spectral reconstruction** (31 bands, 400–700 nm, NTIRE 2020) and **multi-seed downstream object detection** (YOLO11s, RT-DETR-l, Faster R-CNN ResNet-50-FPN V1) on PASCAL VOC 2012.

---

## Repository Structure

```text
rgb2hsi-object-detection/
├── stage1_reconstruction/       # Stage I: 17 spectral reconstruction configs on NTIRE 2020
│   ├── models/                  # CNN, Attention/Gated, Transformer, and SSM (HSI-Mamba) models
│   ├── dataset.py               # NTIRE 2020 data loader
│   ├── losses.py                # L1 / MRAE spectral losses
│   ├── main.py                  # Stage I training entry point
│   └── test.py                  # MRAE, RMSE, PSNR, SSIM, SAM evaluation
├── stage2_detection/            # Stage II: Multi-seed VOC 2012 detection & 3/31 stem adaptation
│   ├── colab_voc_yolo_rtdetr_train.py
│   ├── voc_training.py
│   ├── hsi_pipeline.py
│   ├── spectral_model.py
│   ├── faster_rcnn.py
│   └── hsi_dataset.py
├── fusion_and_analysis/         # Statistical analysis & paper figure generation
│   ├── bootstrap_stats.py       # Paired seed deltas and 95% percentile bootstrap CIs (10,000 resamples)
│   ├── generate_detection_figures.py
│   └── generate_qualitative_figure.py
├── configs/                     # Exact hyperparameter specifications (Table 4)
│   ├── ntire2020_stage1.yaml
│   ├── voc2012_yolo_rtdetr.yaml
│   └── voc2012_fasterrcnn.yaml
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/Gokorotto/rgb2hsi-object-detection.git
cd rgb2hsi-object-detection
pip install -r requirements.txt
```

---

## Datasets

Raw datasets and trained model weights are not tracked in this repository. Please obtain them from their official sources:

1. **NTIRE 2020 Spectral Reconstruction Challenge (Clean Track):** 450 training / 10 validation RGB–HSI pairs (31 bands, 400–700 nm, 10 nm step).
2. **PASCAL VOC 2012:** Official `train` (5,717 images) and `val` (5,823 images, 20 categories) splits.

---

## Key Quantitative Results

### Stage I — NTIRE 2020 Spectral Reconstruction (Top Models of 17 Evaluated)

| Paradigm | Model | MRAE ↓ | RMSE ↓ | PSNR (dB) ↑ | SSIM ↑ | SAM ↓ |
|---|---|---:|---:|---:|---:|---:|
| Transformer | **Restormer-Large** | **0.0497** | 0.0159 | **37.19** | **0.9895** | **0.0551** |
| Transformer | MST-Large | 0.0526 | **0.0154** | **37.19** | 0.9886 | 0.0568 |
| Attention | AWAN-Large | 0.0625 | 0.0187 | 35.93 | 0.9783 | 0.0648 |
| SSM | HSI-Mamba | 0.0910 | 0.0232 | 33.41 | 0.9705 | 0.0815 |
| CNN | HSCNN-Large | 0.0947 | 0.0228 | 34.08 | 0.9605 | 0.0763 |

### Stage II — Multi-Seed PASCAL VOC 2012 Detection (5 Seeds: 42, 123, 456, 789, 999)

| Detector | Rule ($n$) | RGB mAP$_{50}$ | Restormer-HSI mAP$_{50}$ | Paired $\Delta\text{mAP}_{50}$ [95% CI] |
|---|---|---:|---:|---:|
| YOLO11s | Best Ep. (5) | 0.7148 ± 0.0024 | 0.6918 ± 0.0033 | -0.0231 [-0.0264, -0.0206] |
| Faster R-CNN (V1) | Best Ep. (5) | 0.6683 ± 0.0021 | 0.6470 ± 0.0026 | -0.0213 [-0.0245, -0.0175] |
| RT-DETR-l | Epoch 30 (5) | 0.7812 ± 0.0044 | 0.7454 ± 0.0137 | -0.0358 [-0.0448, -0.0202] |
| RT-DETR-l (Repeated-RGB) | Epoch 30 (3) | 0.7807 ± 0.0054 | 0.7675 ± 0.0052 | -0.0132 ± 0.0072 |

- **Reconstruction-to-Detection Ablation (Faster R-CNN, Seeds 42 & 123):** Restormer-Large (`0.6486`) > AWAN-Large (`0.5983`) > HSCNN-Large (`0.5830`).
- **Decision-Level Spatial-Spectral NMS Fusion (RT-DETR-l, Seed 42):** Ensemble **E1** ($\text{IoU}=0.70$) achieves **0.7958 mAP$_{50}$ / 0.6250 mAP$_{50:95}$** (+1.84 / +1.30 pp over Seed 42 RGB baseline; improves AP$_{50:95}$ in 19/20 VOC classes over Native31 HSI). Peak mAP$_{50}$ reaches **0.8001** at $\text{IoU}=0.60$ (**F3**).

---

## License

This project is released under the [MIT License](LICENSE).
