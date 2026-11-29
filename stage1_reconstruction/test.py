"""
Test scripti: Bağımsız test seti üzerinde model değerlendirmesi.

Kullanım:
    python test.py                    # HSCNN (varsayılan)
    python test.py --model unet
    python test.py --model uformer
    python test.py --all              # Tüm modelleri test et
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_fn

from model import create_model, available_models
from dataset import HSIDataset
from losses import HSCLoss


def calculate_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """Tek bir batch için metrikleri hesapla."""
    with torch.no_grad():
        mse = torch.mean((pred - target) ** 2).item()
        rmse = np.sqrt(mse)
        psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float("inf")
        mae = torch.mean(torch.abs(pred - target)).item()

        # SAM (per-pixel, sonra ortalama)
        pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
        target_flat = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])
        dot = torch.sum(pred_flat * target_flat, dim=1)
        pred_norm = torch.norm(pred_flat, dim=1)
        target_norm = torch.norm(target_flat, dim=1)
        cos = dot / (pred_norm * target_norm + 1e-8)
        cos = torch.clamp(cos, -1 + 1e-7, 1 - 1e-7)
        sam = torch.mean(torch.acos(cos)).item()

        # MRAE
        mrae = torch.mean(torch.abs(pred - target) / (target + 1e-8)).item()

        # ERGAS
        rmse_per_band = torch.sqrt(torch.mean((pred - target)**2, dim=[2, 3]))
        mean_per_band = torch.mean(target, dim=[2, 3])
        ergas_val = 100 * torch.sqrt(torch.mean((rmse_per_band / (mean_per_band + 1e-8))**2, dim=1))
        ergas = torch.mean(ergas_val).item()

    # SSIM
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    ssim_val = 0.0
    b_size, c_size, _, _ = pred_np.shape
    for b in range(b_size):
        for c in range(c_size):
            ssim_val += ssim_fn(target_np[b, c], pred_np[b, c], data_range=1.0)
    ssim_val /= (b_size * c_size)

    return {"mse": mse, "rmse": rmse, "psnr": psnr, "mae": mae, "sam": sam, "mrae": mrae, "ergas": ergas, "ssim": ssim_val}


def test_model(model, dataloader, device):
    """Modeli test et ve per-image metrikleri döndür."""
    model.eval()
    all_metrics = {"mse": [], "rmse": [], "psnr": [], "mae": [], "sam": [], "mrae": [], "ergas": [], "ssim": []}

    with torch.no_grad():
        for imgs, targets in tqdm(dataloader, desc="  Test"):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=device.type == "cuda"):
                pred = model(imgs)

            # float32'ye geri dön (metrik hesaplama için)
            pred = pred.float()
            targets = targets.float()

            metrics = calculate_metrics(pred, targets)
            for k, v in metrics.items():
                all_metrics[k].append(v)

    # Ortalama ve std
    avg = {k: float(np.mean(v)) for k, v in all_metrics.items()}
    std = {k: float(np.std(v)) for k, v in all_metrics.items()}

    return avg, std, all_metrics


def load_model(model_name: str, checkpoint_path: str, device: torch.device):
    """Model yükle."""
    if model_name == "uformer":
        model = create_model(
            model_name, in_ch=3, out_ch=7,
            base=32, depths=[1, 1, 1, 1], window_size=4, num_heads=2,
        )
    else:
        model = create_model(model_name, in_ch=3, out_ch=7)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "?")
    val_loss = checkpoint.get("val_loss", "?")
    print(f"  Yüklendi: {checkpoint_path} (epoch {epoch}, val_loss {val_loss:.6f})")

    return model


def test_single_model(model_name: str, device: torch.device, test_loader: DataLoader, exp_name: str = None):
    """Tek model test et."""
    save_name = exp_name if exp_name else model_name
    checkpoint_path = os.path.join("checkpoints", save_name, "best_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"  [ATLANDI] Checkpoint bulunamadı: {checkpoint_path}")
        return None

    model = load_model(model_name, checkpoint_path, device)
    avg, std, per_image = test_model(model, test_loader, device)

    # Sonuçları yazdır
    print(f"\n  {'Metrik':<10} {'Ortalama':>12} {'± Std':>12}")
    print(f"  {'─'*36}")
    print(f"  {'MSE':<10} {avg['mse']:>12.6f} ± {std['mse']:.6f}")
    print(f"  {'RMSE':<10} {avg['rmse']:>12.6f} ± {std['rmse']:.6f}")
    print(f"  {'PSNR (dB)':<10} {avg['psnr']:>12.2f} ± {std['psnr']:.2f}")
    print(f"  {'MAE':<10} {avg['mae']:>12.6f} ± {std['mae']:.6f}")
    print(f"  {'SAM (rad)':<10} {avg['sam']:>12.6f} ± {std['sam']:.6f}")
    print(f"  {'MRAE':<10} {avg['mrae']:>12.6f} ± {std['mrae']:.6f}")
    print(f"  {'ERGAS':<10} {avg['ergas']:>12.6f} ± {std['ergas']:.6f}")
    print(f"  {'SSIM':<10} {avg['ssim']:>12.6f} ± {std['ssim']:.6f}")

    # Kaydet
    results_dir = os.path.join("results", save_name)
    os.makedirs(results_dir, exist_ok=True)
    results = {"avg": avg, "std": std, "per_image": per_image}
    with open(os.path.join(results_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return avg


def main():
    parser = argparse.ArgumentParser(description="RGB→HSI model testi (bağımsız test seti)")
    parser.add_argument("--model", type=str, default="hscnn", choices=available_models())
    parser.add_argument("--exp_name", type=str, default=None, help="Özel model klasörü")
    parser.add_argument("--all", action="store_true", help="Tüm modelleri test et")
    parser.add_argument("--test_rgb", type=str, default="data/test/rgb")
    parser.add_argument("--test_hsi", type=str, default="data/test/hsi")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--img_size", type=int, nargs=2, default=None, metavar=("H", "W"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Test seti kontrol
    if not os.path.isdir(args.test_rgb) or not os.path.isdir(args.test_hsi):
        print(f"HATA: Test klasörleri bulunamadı!")
        print(f"  RGB: {args.test_rgb}")
        print(f"  HSI: {args.test_hsi}")
        print("Önce data_preprocessing.py çalıştırın.")
        return

    models_to_test = available_models() if args.all else [args.model.lower()]
    all_results = {}

    for model_name in models_to_test:
        # Uformer için farklı boyut
        if args.img_size:
            img_size = tuple(args.img_size)
        else:
            img_size = (128, 128) if model_name == "uformer" else (256, 256)

        test_dataset = HSIDataset(
            args.test_rgb, args.test_hsi,
            target_size=img_size, augment=False,
        )
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size,
            shuffle=False, num_workers=0,
        )

        print(f"\n{'='*60}")
        print(f"Model: {model_name.upper()} | Test: {len(test_dataset)} görüntü | Boyut: {img_size}")
        print(f"{'='*60}")

        result = test_single_model(model_name, device, test_loader, exp_name=args.exp_name)
        if result:
            save_name = args.exp_name if args.exp_name else model_name
            all_results[save_name] = result

    # Karşılaştırma tablosu
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("MODEL KARŞILAŞTIRMASI (Bağımsız Test Seti)")
        print(f"{'='*60}")

        header = f"{'Metrik':<12}"
        for name in all_results:
            header += f" {name.upper():>12}"
        print(header)
        print("─" * len(header))

        for metric in ["mse", "rmse", "psnr", "mae", "sam", "mrae", "ergas", "ssim"]:
            row = f"{metric.upper():<12}"
            values = [all_results[n][metric] for n in all_results]
            best_idx = np.argmin(values) if metric not in ["psnr", "ssim"] else np.argmax(values)
            for i, name in enumerate(all_results):
                val = all_results[name][metric]
                marker = " ★" if i == best_idx else "  "
                if metric in ["psnr", "ergas"]:
                    row += f" {val:>10.2f}{marker}"
                elif metric == "ssim":
                    row += f" {val:>10.4f}{marker}"
                else:
                    row += f" {val:>10.6f}{marker}"
            print(row)

        # Karşılaştırma sonucunu kaydet
        os.makedirs("results", exist_ok=True)
        with open("results/comparison.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nKarşılaştırma kaydedildi: results/comparison.json")


if __name__ == "__main__":
    main()
