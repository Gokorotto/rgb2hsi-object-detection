# Evaluating Object Detection on Hyperspectral Images Reconstructed from RGB Images

Code, configs, and raw result tables for our two-stage evaluation of **RGB-to-HSI spectral reconstruction** (31 bands, 400–700 nm on NTIRE 2020) and **downstream object detection** (YOLO11s, Faster R-CNN ResNet-50-FPN V1, and RT-DETR-l on PASCAL VOC 2012).

## Repository Layout

```text
rgb2hsi-object-detection/
├── configs/                                # training & evaluation yaml configs
│   ├── ntire2020_stage1.yaml
│   ├── voc2012_yolo_rtdetr.yaml
│   └── voc2012_fasterrcnn.yaml
├── results/                                # machine-readable csv tables for all manuscript numbers
│   ├── stage1_ntire2020_17models.csv       # 17 stage 1 models (params, mrae, rmse, psnr, ssim, sam)
│   ├── stage2_voc2012_multiseed.csv        # per-seed rgb / hsi / repeated-rgb scores
│   ├── stage2_reconstructor_ablation.csv   # 2-seed faster r-cnn across restormer / awan / hscnn
│   ├── stage2_seed42_ablations.csv         # 15 seed-42 rt-detr-l rows (B1..F3, Res1..Res2)
│   └── stage2_seed42_per_class_ap.csv      # 20-class voc ap50:95 (B2, C1, E1 - B2)
├── stage1_reconstruction/                  # stage 1: 3 -> 31 band reconstruction on ntire 2020
│   ├── models/                             # 11 architecture files (17 configs in __init__.py)
│   ├── benchmark_models.py                 # verify param counts & 3->31 forward shapes for all 17 models
│   ├── dataset.py                          # paired rgb / 31-band hsi dataset
│   ├── data_preprocessing.py               # .mat extraction helper
│   ├── losses.py                           # l1, mrae, sam losses
│   ├── main.py                             # stage 1 train / dry-run / eval cli
│   └── test.py                             # mrae, rmse, psnr, ssim, sam evaluator
├── stage2_detection/                       # stage 2: voc 2012 multi-seed detection (3/31 stem init)
│   ├── spectral_model.py                   # restormer-large inference model (6 blocks, dim=96, 8 heads)
│   ├── hsi_pipeline.py                     # fail-closed rgb -> 31-band .pt synthesis + sha256 manifest
│   ├── verify_hsi_pipeline.py              # cube / checkpoint integrity audit
│   ├── voc_training.py                     # yolo11s & rt-detr-l (rgb / hsi / rep31) runner
│   ├── run_voc_queue.py                    # multi-seed training queue
│   ├── train_fasterrcnn_v1_hsi.py          # faster r-cnn v1 31-ch/3-ch trainer & evaluator
│   └── colab_voc_yolo_rtdetr_train.py      # colab entry point
├── fusion_and_analysis/                    # step 3 fusion, exact bootstrap stats, v5 figures
│   ├── decision_fusion.py                  # class-wise nms (0.60/0.70/0.80) + wbf (0.55) + 101-pt mAP
│   ├── bootstrap_stats.py                  # exact 5^5=3,125 paired bootstrap CIs + 4-seed sensitivity
│   ├── generate_fig1_v5.py                 # fig 1 workflow pdf/png
│   └── generate_v5_figures.py              # fig 2, fig 3 (ablations), fig s1 pdf/png
└── legacy/                                 # archived early 7-band / colab prototype helpers & v4 plots
```

## Setup

```bash
git clone https://github.com/Gokorotto/rgb2hsi-object-detection.git
cd rgb2hsi-object-detection
pip install -r requirements.txt
```

## Quick Verification (No Dataset Required)

```bash
# 1. check exact 5^5=3,125 paired bootstrap CIs, 4-seed sensitivity, and per-class summary
python fusion_and_analysis/bootstrap_stats.py

# 2. run decision-level nms / wbf + 101-pt mAP self-test
python fusion_and_analysis/decision_fusion.py --self_test

# 3. verify parameter counts and 3->31 forward shapes for all 17 stage 1 models
cd stage1_reconstruction && python benchmark_models.py && cd ..

# 4. dry-run faster r-cnn v1 (31-ch hsi and 3-ch rgb)
python stage2_detection/train_fasterrcnn_v1_hsi.py --mode hsi --dry_run

# 5. regenerate all v5 vector figures
python fusion_and_analysis/generate_fig1_v5.py --out-dir figures_v5
python fusion_and_analysis/generate_v5_figures.py --out-dir figures_v5
```

## Running the Full Pipeline

### Stage I — Spectral Reconstruction (NTIRE 2020 Clean, 450 train / 10 val)

```bash
cd stage1_reconstruction
python data_preprocessing.py --track clean --split official --base_dir /path/to/NTIRE2020
python main.py --model restormer_large --out_ch 31 --epochs 100 --batch_size 16 --lr 2e-4 --patch_size 128
python test.py --model restormer_large --out_ch 31 --test_rgb data/val/rgb --test_hsi data/val/hsi --batch_size 1
```

**Local adaptation notes (`stage1_reconstruction/models/`):**
- `restormer_small/base/large`: single-resolution stack (`L=4/4/6`, `dim=48/64/96`, `4/4/8` heads; `0.14M/0.24M/0.74M` params) with pre-LN, fused `1x1 + 3x3` DWConv QKV, L2-normalized MDTA + learnable temperature, and GELU-gated GDFN.
- `hdnet`: 6 single-resolution residual conv blocks + spatial-channel gating (`0.47M` params, no frequency branch).
- `awan/awan_large`: 8/12 residual channel-spatial attention blocks (`0.69M/2.20M` params, no CSS prior).
- `hscnn/wide/large`: encoder-decoder with 4/4/16 residual bottlenecks (`5.65M/22.53M/19.82M` params).
- `mamba` (`HSIMamba`): 4 VisualMamba blocks using pure-PyTorch `torch.cumsum` gated `SimplifiedSSM` (`0.27M` params, no CUDA S6 kernels).

### Stage II — Object Detection (PASCAL VOC 2012, 5,717 train / 5,823 val)

1. **Synthesize 31-band cubes:** `stage2_detection/hsi_pipeline.py` (`convert`) and audit via `stage2_detection/verify_hsi_pipeline.py`.
2. **YOLO11s & RT-DETR-l (`rgb`, `rep31`, `hsi`):**
   ```bash
   python stage2_detection/voc_training.py \
     --voc-root /path/to/VOC2012 --hsi-dir /path/to/voc_hsi \
     --spectral-checkpoint /path/to/restormer_large.pth \
     --pretrained /path/to/rtdetr-l.pt --detector rtdetr \
     --output-dir runs/rtdetr_s42 --seed 42 --epochs 30 --batch 8 --imgsz 512 \
     --representations rgb rep31 hsi --execute
   ```
   Augmentations are matched across RGB, Repeated-RGB, and HSI (`fliplr=0.5`, `hsv_*=0`, `mosaic=0`, `mixup=0`, `Albumentations` disabled, `amp=False`, `ultralytics==8.4.174`).
3. **Faster R-CNN ResNet-50-FPN V1:**
   ```bash
   python stage2_detection/train_fasterrcnn_v1_hsi.py \
     --mode hsi --voc_root /path/to/VOC2012 --hsi_dir /path/to/voc_hsi_uint8 \
     --seed 42 --epochs 30 --batch_size 4 --imgsz 512 --lr 1e-4 --weight_decay 5e-4
   ```
4. **Decision-level box fusion (`B2` + `C1`, Seed 42):**
   ```bash
   python fusion_and_analysis/decision_fusion.py \
     --pred_a b2_preds.jsonl.gz --pred_b c1_preds.jsonl.gz --method nms --iou 0.70
   ```

## Summary of Results

Complete tables are stored in `results/*.csv`.

| Detector | Rule ($n$) | RGB mAP$_{50}$ | Restormer-HSI mAP$_{50}$ | Paired $\Delta\text{mAP}_{50}$ [Exact 95% CI] |
|---|---|---:|---:|---:|
| YOLO11s | Best Ep. (5) | 0.7148 ± 0.0024 | 0.6918 ± 0.0033 | -0.0231 [-0.0264, -0.0206] |
| Faster R-CNN (V1) | Best Ep. (5) | 0.6683 ± 0.0021 | 0.6470 ± 0.0026 | -0.0213 [-0.0245, -0.0175] |
| RT-DETR-l | Ep. 30 (5) | 0.7812 ± 0.0046 | 0.7452 ± 0.0136 | -0.0360 [-0.0451, -0.0203] |
| RT-DETR-l (`uint8` sensitivity) | Ep. 30 (4) | 0.7829 ± 0.0029 | 0.7392 ± 0.0018 | -0.0437 ± 0.0025 |
| RT-DETR-l (Repeated-RGB) | Ep. 30 (3) | 0.7805 ± 0.0055 | 0.7675 ± 0.0052 | -0.0130 ± 0.0073 |

- **Reconstructor ablation (Faster R-CNN V1, Seeds 42 & 123):** Restormer-Large (`0.6486 / 0.4202`) > AWAN-Large (`0.5983 / 0.3844`) > HSCNN-Large (`0.5830 / 0.3749`).
- **Seed 42 decision-level fusion (`B2 + C1`, val-tuned):** Class-wise NMS `E1` ($\theta=0.70$) reaches `0.7958` mAP$_{50}$ / `0.6250` mAP$_{50:95}$ (vs. Seed 42 single RGB `B1` `0.7774 / 0.6120`, improving per-class AP$_{50:95}$ over `B2` in `19/20` classes); `F3` ($\theta=0.60$) reaches `0.8001` mAP$_{50}$ (`0.6219` mAP$_{50:95}$).

## Datasets & License

Datasets are not bundled; obtain NTIRE 2020 Clean (ARAD-HS), PASCAL VOC 2012, and MS COCO 2017 from their official sources. Code is released under the [MIT License](LICENSE).
