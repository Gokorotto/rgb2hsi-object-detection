import argparse
import csv
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou

CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_IDX = {c: i + 1 for i, c in enumerate(CLASSES)}


# parse voc xml boxes (difficult included)
def parse_voc_annotation(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_TO_IDX:
            continue
        b = obj.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(CLASS_TO_IDX[name])
    if boxes:
        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)
    return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)


# voc dataset for 3-ch rgb or 31-ch hsi .pt cubes
class VOCDetectionDataset(Dataset):
    def __init__(self, voc_root: Path, image_ids, mode="hsi", hsi_dir=None, training=False):
        self.voc_root = voc_root
        self.image_ids = image_ids
        self.mode = mode
        self.hsi_dir = hsi_dir
        self.training = training

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        img_id = self.image_ids[index]
        if self.mode == "hsi":
            cube = torch.load(self.hsi_dir / f"{img_id}.pt", map_location="cpu", weights_only=True)
            image = cube.float() / 255.0 if cube.dtype == torch.uint8 else cube.float()
        else:
            pil = Image.open(self.voc_root / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
            image = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)

        boxes, labels = parse_voc_annotation(self.voc_root / "Annotations" / f"{img_id}.xml")
        _, _, width = image.shape

        # horizontal flip only
        if self.training and random.random() < 0.5:
            image = image.flip(-1)
            if len(boxes):
                old_x1, old_x2 = boxes[:, 0].clone(), boxes[:, 2].clone()
                boxes[:, 0] = width - old_x2
                boxes[:, 2] = width - old_x1

        return image.contiguous(), {"boxes": boxes, "labels": labels, "image_id": torch.tensor([index])}


def collate_fn(batch):
    return tuple(zip(*batch))


# empirical per-channel mean/std from 256 random train cubes resized to 64x64
def compute_empirical_hsi_stats(train_ids, hsi_dir: Path, sample_count=256, seed=42):
    rng = np.random.default_rng(seed)
    indexes = sorted(rng.choice(len(train_ids), size=min(sample_count, len(train_ids)), replace=False).tolist())
    samples = []
    for idx in indexes:
        x = torch.load(hsi_dir / f"{train_ids[idx]}.pt", map_location="cpu", weights_only=True)
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
        x = F.interpolate(x.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False)[0]
        samples.append(x.flatten(1))
    pixels = torch.cat(samples, dim=1)
    return pixels.mean(dim=1).tolist(), pixels.std(dim=1, unbiased=False).clamp_min(1e-3).tolist()


# faster r-cnn resnet50-fpn v1 with 3/31 cyclic stem init
def make_fasterrcnn_v1(in_channels=31, imgsz=512, image_mean=None, image_std=None, pretrained=True):
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)

    if in_channels != 3:
        old = model.backbone.body.conv1
        new = torch.nn.Conv2d(in_channels, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            rep = (in_channels + 2) // 3
            new.weight.copy_(old.weight.detach().repeat(1, rep, 1, 1)[:, :in_channels] * (3.0 / float(in_channels)))
        model.backbone.body.conv1 = new
        if image_mean is not None and image_std is not None:
            model.transform.image_mean = list(image_mean)
            model.transform.image_std = list(image_std)

    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, len(CLASSES) + 1)
    model.transform.min_size = (imgsz,)
    model.transform.max_size = imgsz
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.detections_per_img = 300
    return model


# evaluate with ultralytics ap_per_class (same metric as yolo11s/rt-detr-l)
def evaluate_map(model, loader, device):
    from ultralytics.utils.metrics import ap_per_class

    model.eval()
    thresholds = torch.linspace(0.50, 0.95, 10, device=device)
    tp_rows, confs, pred_cls, gt_cls = [], [], [], []

    with torch.no_grad():
        for images, targets in loader:
            outputs = model([img.to(device) for img in images])
            for out, tgt in zip(outputs, targets):
                gt_b = tgt["boxes"].to(device)
                gt_c = tgt["labels"].to(device) - 1
                pr_b = out["boxes"]
                pr_c = out["labels"] - 1
                sc = out["scores"]

                gt_cls.extend(gt_c.cpu().numpy().tolist())
                correct = np.zeros((len(pr_b), 10), dtype=bool)

                if len(pr_b) and len(gt_b):
                    ious = (box_iou(gt_b, pr_b) * (gt_c[:, None] == pr_c[None, :])).cpu().numpy()
                    for j, thr in enumerate(thresholds.cpu().tolist()):
                        m = np.array(np.nonzero(ious >= thr)).T
                        if len(m):
                            if len(m) > 1:
                                m = m[ious[m[:, 0], m[:, 1]].argsort()[::-1]]
                                m = m[np.unique(m[:, 1], return_index=True)[1]]
                                m = m[np.unique(m[:, 0], return_index=True)[1]]
                            correct[m[:, 1].astype(int), j] = True

                tp_rows.append(correct)
                confs.extend(sc.cpu().numpy().tolist())
                pred_cls.extend(pr_c.cpu().numpy().tolist())

    tp = np.concatenate(tp_rows, axis=0)
    res = ap_per_class(
        tp,
        np.asarray(confs, dtype=np.float32),
        np.asarray(pred_cls, dtype=np.float32),
        np.asarray(gt_cls, dtype=np.float32),
        plot=False,
        names=dict(enumerate(CLASSES)),
    )
    ap = res[5]
    return float(ap[:, 0].mean()), float(ap.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rgb", "hsi"], default="hsi")
    p.add_argument("--voc_root", type=Path, default=Path("VOCdevkit/VOC2012"))
    p.add_argument("--hsi_dir", type=Path, default=Path("voc_hsi_uint8"))
    p.add_argument("--out_dir", type=Path, default=Path("runs/fasterrcnn_v1"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    in_ch = 31 if args.mode == "hsi" else 3
    if args.dry_run:
        mean = [0.5] * in_ch if in_ch != 3 else None
        std = [0.25] * in_ch if in_ch != 3 else None
        model = make_fasterrcnn_v1(in_ch, args.imgsz, mean, std, pretrained=False).to(device).eval()
        with torch.no_grad():
            out = model([torch.rand(in_ch, 256, 256, device=device)])
        print(f"dry run ok ({in_ch}-ch, score_thresh={model.roi_heads.score_thresh}, max_det={model.roi_heads.detections_per_img}, dets={len(out[0]['boxes'])})")
        return

    train_ids = (args.voc_root / "ImageSets/Main/train.txt").read_text(encoding="utf-8").splitlines()
    val_ids = (args.voc_root / "ImageSets/Main/val.txt").read_text(encoding="utf-8").splitlines()
    hsi_mean, hsi_std = compute_empirical_hsi_stats(train_ids, args.hsi_dir) if args.mode == "hsi" else (None, None)

    train_loader = DataLoader(
        VOCDetectionDataset(args.voc_root, train_ids, args.mode, args.hsi_dir, training=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        VOCDetectionDataset(args.voc_root, val_ids, args.mode, args.hsi_dir, training=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )

    model = make_fasterrcnn_v1(in_ch, args.imgsz, hsi_mean, hsi_std, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: max(0.01, 1.0 - 0.99 * ep / args.epochs))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"fasterrcnn_v1_{args.mode}_seed{args.seed}.csv"
    best_map95 = -1.0

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "mAP50", "mAP50_95", "lr"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            for images, targets in train_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss = sum(model(images, targets).values())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item())

            avg_loss = loss_sum / max(1, len(train_loader))
            map50, map95 = evaluate_map(model, val_loader, device)
            lr_now = optimizer.param_groups[0]["lr"]
            w.writerow([epoch, f"{avg_loss:.6f}", f"{map50:.6f}", f"{map95:.6f}", f"{lr_now:.8f}"])
            f.flush()
            print(f"ep {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | mAP50={map50:.4f} | mAP50:95={map95:.4f} | lr={lr_now:.2e}")

            if map95 > best_map95:
                best_map95 = map95
                ckpt_name = f"best_{args.mode}_seed{args.seed}.pt"
                torch.save({"epoch": epoch, "model": model.state_dict(), "mAP50": map50, "mAP50_95": map95}, args.out_dir / ckpt_name)
            scheduler.step()


if __name__ == "__main__":
    main()
