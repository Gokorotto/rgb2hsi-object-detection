import argparse
import json
import os

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HSIDataset
from models import available_models, create_model


# per-scene reconstruction metrics (mrae, rmse, psnr, sam, ssim)
def calculate_metrics(pred, target):
    with torch.no_grad():
        mse = torch.mean((pred - target) ** 2).item()
        rmse = float(np.sqrt(mse))
        psnr = float(20 * np.log10(1.0 / np.sqrt(mse))) if mse > 0 else float("inf")
        mae = torch.mean(torch.abs(pred - target)).item()

        # sam in radians
        p_flat = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
        t_flat = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])
        cos = torch.sum(p_flat * t_flat, dim=1) / (torch.norm(p_flat, dim=1) * torch.norm(t_flat, dim=1) + 1e-8)
        sam = torch.mean(torch.acos(torch.clamp(cos, -1 + 1e-7, 1 - 1e-7))).item()

        # mrae
        mrae = torch.mean(torch.abs(pred - target) / (target + 1e-8)).item()

        # ergas
        rmse_b = torch.sqrt(torch.mean((pred - target) ** 2, dim=[2, 3]))
        mean_b = torch.mean(target, dim=[2, 3])
        ergas = torch.mean(100 * torch.sqrt(torch.mean((rmse_b / (mean_b + 1e-8)) ** 2, dim=1))).item()

    # band-averaged ssim
    p_np = pred.detach().cpu().numpy()
    t_np = target.detach().cpu().numpy()
    b_sz, c_sz = p_np.shape[:2]
    ssim_val = sum(ssim_fn(t_np[b, c], p_np[b, c], data_range=1.0) for b in range(b_sz) for c in range(c_sz))
    ssim_val /= (b_sz * c_sz)

    return {"mse": mse, "rmse": rmse, "psnr": psnr, "mae": mae, "sam": sam, "mrae": mrae, "ergas": ergas, "ssim": float(ssim_val)}


def test_model(model, loader, device):
    model.eval()
    all_m = {k: [] for k in ("mse", "rmse", "psnr", "mae", "sam", "mrae", "ergas", "ssim")}

    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc="eval"):
            imgs, targets = imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=False):
                pred = model(imgs)
            m = calculate_metrics(pred.float(), targets.float())
            for k, v in m.items():
                all_m[k].append(v)

    avg = {k: float(np.mean(v)) for k, v in all_m.items()}
    std = {k: float(np.std(v)) for k, v in all_m.items()}
    return avg, std, all_m


def load_model(model_name, ckpt_path, device, out_ch=31):
    model = create_model(model_name, in_ch=3, out_ch=out_ch)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    return model.to(device).eval()


def eval_one(model_name, device, loader, exp_name=None, out_ch=31, strict=True):
    save_name = exp_name or model_name
    ckpt_path = os.path.join("checkpoints", save_name, "best_model.pth")
    if not os.path.exists(ckpt_path):
        if strict:
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        print(f"skip (no ckpt): {ckpt_path}")
        return None

    model = load_model(model_name, ckpt_path, device, out_ch=out_ch)
    avg, std, per_img = test_model(model, loader, device)

    for k in ("mrae", "rmse", "psnr", "ssim", "sam"):
        print(f"  {k:<6} {avg[k]:.4f} +- {std[k]:.4f}")

    res_dir = os.path.join("results", save_name)
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump({"avg": avg, "std": std, "per_image": per_img}, f, indent=2)
    return avg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="restormer_large", choices=available_models())
    p.add_argument("--out_ch", type=int, default=31)
    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--test_rgb", type=str, default="data/val/rgb")
    p.add_argument("--test_hsi", type=str, default="data/val/hsi")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--allow_batched", action="store_true", help="allow batch_size > 1 (changes scene-macro rmse/psnr)")
    p.add_argument("--img_size", type=int, nargs=2, default=None, metavar=("H", "W"))
    args = p.parse_args()

    if args.batch_size != 1 and not args.allow_batched:
        raise ValueError("use --batch_size 1 for exact scene-macro rmse/psnr (or pass --allow_batched)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isdir(args.test_rgb) or not os.path.isdir(args.test_hsi):
        raise FileNotFoundError(f"missing dirs: {args.test_rgb} / {args.test_hsi}")

    names = available_models() if args.all else [args.model.lower()]
    summary = {}

    for name in names:
        img_size = tuple(args.img_size) if args.img_size else ((128, 128) if name == "uformer" else (256, 256))
        ds = HSIDataset(args.test_rgb, args.test_hsi, target_size=img_size, augment=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(f"\n[{name}] n={len(ds)} size={img_size}")
        res = eval_one(name, device, loader, exp_name=args.exp_name, out_ch=args.out_ch, strict=not args.all)
        if res:
            summary[args.exp_name or name] = res

    if len(summary) > 1:
        os.makedirs("results", exist_ok=True)
        with open("results/comparison.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
