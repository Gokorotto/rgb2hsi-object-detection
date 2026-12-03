import argparse
import csv
from pathlib import Path

import torch
from models import create_model

# all 17 benchmarked stage 1 configs (3 -> 31 bands)
STAGE1_17 = [
    ("HSCNN-Base", "hscnn", {}),
    ("HSCNN-Wide", "hscnn_wide", {}),
    ("HSCNN-Large", "hscnn_large", {}),
    ("U-Net", "unet", {}),
    ("HDNet", "hdnet", {}),
    ("ConvMixer", "convmixer", {}),
    ("AWAN-Base", "awan", {}),
    ("AWAN-Large", "awan_large", {}),
    ("NAFNet-Base", "nafnet", {}),
    ("NAFNet-Small", "nafnet_small", {}),
    ("Restormer-Small", "restormer_small", {}),
    ("Restormer-Base", "restormer", {}),
    ("Restormer-Large", "restormer_large", {}),
    ("MST-Large", "mst_large", {}),
    ("SwinIR", "swinir", {}),
    ("Uformer", "uformer", {}),
    ("HSI-Mamba", "mamba", {}),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_ch", type=int, default=31)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--skip_forward", action="store_true")
    p.add_argument("--no_csv_check", action="store_true")
    args = p.parse_args()

    assert len(STAGE1_17) == 17, f"expected 17 stage1 models, got {len(STAGE1_17)}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(1, 3, args.img_size, args.img_size, device=device)

    # load reference params from csv (fail closed if missing or mismatched)
    csv_path = Path(__file__).resolve().parent.parent / "results" / "stage1_ntire2020_17models.csv"
    ref_params = {}
    if not args.no_csv_check:
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing reference csv: {csv_path}")
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref_params[row["model"]] = float(row["params_m"])
        expected_names = {label for label, _, _ in STAGE1_17}
        if set(ref_params) != expected_names:
            raise AssertionError(f"csv model set mismatch: {set(ref_params) ^ expected_names}")

    print(f"{'model':<18} {'key':<16} {'params(M)':>10} {'shape':>22}")
    print("-" * 70)
    mismatches = []
    for label, key, kw in STAGE1_17:
        m = create_model(key, in_ch=3, out_ch=args.out_ch, **kw).to(device).eval()
        n_m = sum(t.numel() for t in m.parameters()) / 1e6
        shape_str = "skipped"
        if not args.skip_forward:
            with torch.no_grad():
                y = m(x)
            shape_str = str(tuple(y.shape))
            assert y.shape == (1, args.out_ch, args.img_size, args.img_size), f"bad shape for {label}: {y.shape}"
        note = ""
        if label in ref_params and abs(round(n_m, 2) - ref_params[label]) > 0.01:
            note = f"  [csv={ref_params[label]:.2f}]"
            mismatches.append((label, round(n_m, 2), ref_params[label]))
        print(f"{label:<18} {key:<16} {n_m:>10.2f} {shape_str:>22}{note}")
    if mismatches:
        raise AssertionError(f"parameter count mismatch vs csv: {mismatches}")


if __name__ == "__main__":
    main()
