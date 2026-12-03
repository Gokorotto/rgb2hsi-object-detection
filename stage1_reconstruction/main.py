import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import available_models, create_model
from dataset import HSIDataset
from test import calculate_metrics


def train_stage1(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # build 3 -> 31 spectral model
    model = create_model(args.model, in_ch=3, out_ch=args.out_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model} | 3->{args.out_ch} | {n_params / 1e6:.2f}M | {device}")

    # quick forward check without data
    if args.dry_run:
        x = torch.randn(1, 3, args.patch_size, args.patch_size, device=device)
        with torch.no_grad():
            y = model(x)
        print(f"dry run ok: {tuple(x.shape)} -> {tuple(y.shape)}")
        return

    # loaders
    train_ds = HSIDataset(args.train_rgb, args.train_hsi, target_size=(args.patch_size, args.patch_size), augment=True)
    val_ds = HSIDataset(args.val_rgb, args.val_hsi, target_size=(args.patch_size, args.patch_size), augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # l1 loss + adam (stage 1 protocol)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    save_name = args.exp_name or args.model
    ckpt_dir = os.path.join("checkpoints", save_name)
    res_dir = os.path.join("results", save_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    best_mrae = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        # val metrics
        model.eval()
        mrae_list, psnr_list = [], []
        with torch.no_grad():
            for imgs, targets in val_loader:
                preds = model(imgs.to(device)).float()
                m = calculate_metrics(preds, targets.to(device).float())
                mrae_list.append(m["mrae"])
                psnr_list.append(m["psnr"])

        val_mrae = float(np.mean(mrae_list))
        val_psnr = float(np.mean(psnr_list))
        history.append({"epoch": epoch, "train_l1": train_loss, "val_mrae": val_mrae, "val_psnr": val_psnr})
        print(f"ep {epoch:03d}/{args.epochs} | l1={train_loss:.5f} | mrae={val_mrae:.5f} | psnr={val_psnr:.2f}")

        # save best by mrae
        if val_mrae < best_mrae:
            best_mrae = val_mrae
            torch.save(
                {"epoch": epoch, "val_loss": val_mrae, "model_state_dict": model.state_dict()},
                os.path.join(ckpt_dir, "best_model.pth"),
            )

    with open(os.path.join(res_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="restormer_large", choices=available_models())
    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--out_ch", type=int, default=31)
    p.add_argument("--train_rgb", type=str, default="data/train/rgb")
    p.add_argument("--train_hsi", type=str, default="data/train/hsi")
    p.add_argument("--val_rgb", type=str, default="data/val/rgb")
    p.add_argument("--val_hsi", type=str, default="data/val/hsi")
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    args = p.parse_args()

    if args.eval_only:
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "test.py"), "--model", args.model, "--out_ch", str(args.out_ch)]
        if args.exp_name:
            cmd += ["--exp_name", args.exp_name]
        subprocess.run(cmd, check=True)
    else:
        train_stage1(args)


if __name__ == "__main__":
    main()
