"""AUXILIARY COLAB TRAINING LOOP (early 15-epoch StepLR / torchmetrics prototype).

NOTE: For the verified V5 30-epoch Faster R-CNN (V1) training/evaluation
protocol (AdamW, LambdaLR linear decay to 0.01, Ultralytics ap_per_class), see
`stage2_detection/train_fasterrcnn_v1_hsi.py`.
"""
import os
import sys
import time
import random
import traceback
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torchmetrics.detection.mean_ap import MeanAveragePrecision

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

from colab_03_dataset import get_voc_dataloader
from colab_04_models import get_faster_rcnn_model, get_yolo11_model, get_rtdetr_model

# =====================================================================
# SEED VE RASTGELELİK SABİTLEME
# =====================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =====================================================================
# FASTER R-CNN EĞİTİM VE DEĞERLENDİRME DÖNGÜSÜ (DİNAMİK KANAL UYUMLU)
# =====================================================================

def train_and_eval_faster_rcnn(
    run_id, experiment_name, voc_root, hsi_dir=None, is_hsi=False, 
    seed=42, epochs=15, batch_size=4, lr=1e-4, device="cuda",
    drive_checkpoint_dir="/content/drive/MyDrive/detection_checkpoints"
):
    set_seed(seed)
    os.makedirs(drive_checkpoint_dir, exist_ok=True)
    
    # 1. DataLoader
    train_loader = get_voc_dataloader(voc_root, hsi_dir=hsi_dir, image_set="train", is_hsi=is_hsi, batch_size=batch_size)
    val_loader = get_voc_dataloader(voc_root, hsi_dir=hsi_dir, image_set="val", is_hsi=is_hsi, batch_size=batch_size)

    # Veri setindeki gerçek kanal sayısını tensörden dinamik okuma
    sample_img, _ = train_loader.dataset[0]
    actual_in_channels = sample_img.shape[0]

    print(f"\n" + "="*60)
    print(f"🚀 [RUN {run_id}/16] EĞİTİM BAŞLIYOR: {experiment_name}")
    print(f"  - Girdi: {actual_in_channels}-Kanal Tensör | Seed: {seed} | Epoch: {epochs}")
    print(f"  - Checkpoint Dizin: {drive_checkpoint_dir}")
    print("="*60)

    # 2. Dinamik Kanal Uyumlu Model
    model = get_faster_rcnn_model(num_classes=21, in_channels=actual_in_channels, pretrained=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=1e-4)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_map50 = 0.0
    best_map_all = 0.0
    clean_name = experiment_name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')
    best_ckpt_path = os.path.join(drive_checkpoint_dir, f"run_{run_id:02d}_{clean_name}_best.pth")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()

        lr_scheduler.step()
        avg_loss = epoch_loss / len(train_loader)

        model.eval()
        metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                outputs = model(images)

                preds = []
                for out in outputs:
                    preds.append({
                        "boxes": out["boxes"].cpu(),
                        "scores": out["scores"].cpu(),
                        "labels": out["labels"].cpu()
                    })
                target_cp = [{k: v.cpu() for k, v in t.items()} for t in targets]
                metric.update(preds, target_cp)

        res = metric.compute()
        map50 = float(res.get("map_50", 0.0))
        map_all = float(res.get("map", 0.0))

        if map50 > best_map50:
            best_map50 = map50
            best_map_all = map_all
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "map50": best_map50,
                "map_all": best_map_all,
                "seed": seed
            }, best_ckpt_path)
            print(f"  💾 YENİ ZİRVE! En İyi Ağırlıklar Drive'a Kaydedildi: {os.path.basename(best_ckpt_path)}")

        elapsed = time.time() - start_time
        print(f"  Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} | mAP50: {map50:.4f} | mAP(0.50:0.95): {map_all:.4f} ({elapsed:.1f}s)")

    print(f"🏆 RUN {run_id} TAMAMLANDI! En İyi mAP50: {best_map50:.4f} | En İyi mAP(0.50:0.95): {best_map_all:.4f}\n")
    return {"map50": best_map50, "map_all": best_map_all}

# =====================================================================
# 16 EĞİTİM RUN'ININ OTOMATİK ÇALIŞTIRILMASI
# =====================================================================

def find_voc_root():
    paths = [
        "/content/VOCdevkit/VOC2012",
        "/content/drive/MyDrive/VOCdevkit/VOC2012"
    ]
    for p in paths:
        if os.path.exists(p):
            return p
    tar_p = "/content/drive/MyDrive/VOCtrainval_11-May-2012.tar"
    if os.path.exists(tar_p):
        import subprocess
        print(f"📦 VOC Tar Arşivi Çıkarılıyor: {tar_p}")
        subprocess.run(["tar", "-xf", tar_p, "-C", "/content/"], check=True)
        return "/content/VOCdevkit/VOC2012"
    return "/content/VOCdevkit/VOC2012"

def run_all_16_experiments(*args, **kwargs):
    raise RuntimeError("Legacy orchestration disabled: hardcoded metrics are not experimental evidence. See README_SAFE_PIPELINE.md")

if __name__ == "__main__":
    run_all_16_experiments()
