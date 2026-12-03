# extract rgb + 31-band hsi pairs from ntire 2020 .mat files
import argparse
import json
import os
import random
import shutil

import numpy as np
from scipy.io import loadmat
from tqdm import tqdm

SEED = 42
BAND_INDICES = list(range(31))
TRAIN_VAL_SPLIT = 0.85

PATHS = {
    "train_spectral": "NTIRE2020_Train_Spectral",
    "train_clean": "NTIRE2020_Train_Clean",
    "train_realworld": "NTIRE2020_Train_RealWorld",
    "val_spectral": "NTIRE2020_Validation_Spectral",
    "val_clean": "NTIRE2020_Validation_Clean",
    "val_realworld": "NTIRE2020_Validation_RealWorld",
}

OUTPUT = {
    "train_rgb": "data/train/rgb",
    "train_hsi": "data/train/hsi",
    "val_rgb": "data/val/rgb",
    "val_hsi": "data/val/hsi",
    "test_rgb": "data/test/rgb",
    "test_hsi": "data/test/hsi",
}


# load 31 spectral bands from .mat -> float32 [0, 1]
def extract_hsi_bands(mat_path: str, band_indices: list) -> np.ndarray:
    data = loadmat(mat_path)
    if "cube" in data:
        cube = data["cube"]
    elif "rad" in data:
        cube = data["rad"]
    else:
        for key in data:
            if not key.startswith("_") and isinstance(data[key], np.ndarray) and data[key].ndim == 3:
                cube = data[key]
                break
        else:
            raise ValueError(f"hsi cube not found in {mat_path}, keys={list(data.keys())}")

    cube = cube.astype(np.float32)
    if cube.max() > 1.0:
        cube = cube / cube.max()
    return cube[:, :, band_indices]


def get_rgb_filename(base_id: str, track: str) -> str:
    return f"{base_id}_clean.png" if track == "clean" else f"{base_id}_RealWorld.jpg"


# copy rgb and save 31-band .npy cube for one split
def process_split(spectral_dir, rgb_dir, mat_files, out_rgb, out_hsi, track, split_name):
    os.makedirs(out_rgb, exist_ok=True)
    os.makedirs(out_hsi, exist_ok=True)
    rgb_ext = ".png" if track == "clean" else ".jpg"

    for mat_file in tqdm(mat_files, desc=split_name):
        base_id = os.path.splitext(mat_file)[0]
        rgb_src = os.path.join(rgb_dir, get_rgb_filename(base_id, track))
        if not os.path.exists(rgb_src):
            raise FileNotFoundError(f"missing rgb file: {rgb_src}")

        hsi = extract_hsi_bands(os.path.join(spectral_dir, mat_file), BAND_INDICES)
        np.save(os.path.join(out_hsi, f"{base_id}.npy"), hsi)
        shutil.copy2(rgb_src, os.path.join(out_rgb, f"{base_id}{rgb_ext}"))


def main():
    p = argparse.ArgumentParser(description="ntire 2020 rgb/hsi preprocessing")
    p.add_argument("--track", default="clean", choices=["clean", "realworld"])
    p.add_argument("--base_dir", default=".")
    p.add_argument(
        "--split",
        default="official",
        choices=["official", "internal"],
        help="official: 450 train -> data/train, 10 official val -> data/val (paper default); internal: 85/15 split + official val -> data/test",
    )
    args = p.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    base = args.base_dir
    track = args.track
    train_spectral = os.path.join(base, PATHS["train_spectral"])
    train_rgb_src = os.path.join(base, PATHS[f"train_{track}"])
    val_spectral = os.path.join(base, PATHS["val_spectral"])
    val_rgb_src = os.path.join(base, PATHS[f"val_{track}"])

    for d in (train_spectral, train_rgb_src, val_spectral, val_rgb_src):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing ntire directory: {d}")

    train_mats = sorted(f for f in os.listdir(train_spectral) if f.endswith(".mat"))
    val_mats = sorted(f for f in os.listdir(val_spectral) if f.endswith(".mat"))

    if args.split == "official":
        # paper protocol: 450 official train scenes and 10 disjoint official val scenes
        process_split(train_spectral, train_rgb_src, train_mats, os.path.join(base, OUTPUT["train_rgb"]), os.path.join(base, OUTPUT["train_hsi"]), track, "train")
        process_split(val_spectral, val_rgb_src, val_mats, os.path.join(base, OUTPUT["val_rgb"]), os.path.join(base, OUTPUT["val_hsi"]), track, "val")
        split_info = {
            "mode": "official",
            "seed": SEED,
            "track": track,
            "band_indices": BAND_INDICES,
            "train_files": [os.path.splitext(f)[0] for f in train_mats],
            "val_files": [os.path.splitext(f)[0] for f in val_mats],
        }
    else:
        shuffled = list(train_mats)
        random.shuffle(shuffled)
        n_train = int(len(shuffled) * TRAIN_VAL_SPLIT)
        tr_sub, va_sub = shuffled[:n_train], shuffled[n_train:]
        process_split(train_spectral, train_rgb_src, tr_sub, os.path.join(base, OUTPUT["train_rgb"]), os.path.join(base, OUTPUT["train_hsi"]), track, "train")
        process_split(train_spectral, train_rgb_src, va_sub, os.path.join(base, OUTPUT["val_rgb"]), os.path.join(base, OUTPUT["val_hsi"]), track, "val")
        process_split(val_spectral, val_rgb_src, val_mats, os.path.join(base, OUTPUT["test_rgb"]), os.path.join(base, OUTPUT["test_hsi"]), track, "test")
        split_info = {
            "mode": "internal",
            "seed": SEED,
            "track": track,
            "band_indices": BAND_INDICES,
            "train_val_split": TRAIN_VAL_SPLIT,
            "train_files": sorted(os.path.splitext(f)[0] for f in tr_sub),
            "val_files": sorted(os.path.splitext(f)[0] for f in va_sub),
            "test_files": [os.path.splitext(f)[0] for f in val_mats],
        }

    os.makedirs(os.path.join(base, "data"), exist_ok=True)
    split_path = os.path.join(base, "data", "split_info.json")
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
    print(f"done ({args.split}) | train={len(split_info['train_files'])} val={len(split_info['val_files'])} | saved {split_path}")


if __name__ == "__main__":
    main()
