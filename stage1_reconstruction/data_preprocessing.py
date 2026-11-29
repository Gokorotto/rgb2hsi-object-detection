"""
Veri ön işleme: NTIRE2020 .mat dosyalarından RGB + 7-bant HSI çıkarma.

Kullanım:
    python data_preprocessing.py
    python data_preprocessing.py --track realworld   # Real World track
"""
import argparse
import os
import random
import shutil

import numpy as np
from scipy.io import loadmat
from PIL import Image
from tqdm import tqdm

# Tekrarlanabilirlik
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# 31 bant seçimi (400nm - 700nm arası tüm spektral bantlar)
BAND_INDICES = list(range(31))

# Veri kaynakları
PATHS = {
    "train_spectral": "NTIRE2020_Train_Spectral",
    "train_clean": "NTIRE2020_Train_Clean",
    "train_realworld": "NTIRE2020_Train_RealWorld",
    "val_spectral": "NTIRE2020_Validation_Spectral",
    "val_clean": "NTIRE2020_Validation_Clean",
    "val_realworld": "NTIRE2020_Validation_RealWorld",
}

# Çıktı klasörleri
OUTPUT = {
    "train_rgb": "data/train/rgb",
    "train_hsi": "data/train/hsi",
    "val_rgb": "data/val/rgb",
    "val_hsi": "data/val/hsi",
    "test_rgb": "data/test/rgb",
    "test_hsi": "data/test/hsi",
}

TRAIN_VAL_SPLIT = 0.85  # %85 train, %15 validation


def extract_hsi_bands(mat_path: str, band_indices: list) -> np.ndarray:
    """
    .mat dosyasından belirli bantları çıkar.

    Args:
        mat_path: .mat dosya yolu
        band_indices: Seçilecek bant indeksleri

    Returns:
        HSI verisi (H, W, len(band_indices)), float32, [0, 1] aralığında
    """
    data = loadmat(mat_path)
    # NTIRE2020 .mat dosyalarında anahtar 'cube' veya 'rad'
    if "cube" in data:
        cube = data["cube"]
    elif "rad" in data:
        cube = data["rad"]
    else:
        # İlk büyük matrisi bul
        for key in data:
            if not key.startswith("_") and isinstance(data[key], np.ndarray):
                if data[key].ndim == 3:
                    cube = data[key]
                    break
        else:
            raise ValueError(f"HSI küpü bulunamadı: {mat_path}, keys: {list(data.keys())}")

    cube = cube.astype(np.float32)

    # [0, 1] aralığına normalize et
    if cube.max() > 1.0:
        cube = cube / cube.max()

    # Seçili bantları al
    selected = cube[:, :, band_indices]
    return selected


def get_rgb_filename(base_id: str, track: str) -> str:
    """RGB dosya adını oluştur."""
    if track == "clean":
        return f"{base_id}_clean.png"
    else:
        return f"{base_id}_RealWorld.jpg"


def process_split(
    spectral_dir: str,
    rgb_dir: str,
    mat_files: list,
    out_rgb: str,
    out_hsi: str,
    track: str,
    split_name: str,
):
    """
    Belirli bir split için .mat → HSI (.npy) + RGB kopyalama işlemi.
    """
    os.makedirs(out_rgb, exist_ok=True)
    os.makedirs(out_hsi, exist_ok=True)

    for mat_file in tqdm(mat_files, desc=f"{split_name}"):
        base_id = os.path.splitext(mat_file)[0]  # örn: ARAD_HS_0001
        mat_path = os.path.join(spectral_dir, mat_file)

        # HSI bantlarını çıkar
        hsi = extract_hsi_bands(mat_path, BAND_INDICES)
        npy_path = os.path.join(out_hsi, f"{base_id}.npy")
        np.save(npy_path, hsi)

        # RGB kopyala
        rgb_filename = get_rgb_filename(base_id, track)
        rgb_src = os.path.join(rgb_dir, rgb_filename)
        # Çıktıda basit isim kullan (track suffix'i kaldır)
        rgb_ext = ".png" if track == "clean" else ".jpg"
        rgb_dst = os.path.join(out_rgb, f"{base_id}{rgb_ext}")

        if os.path.exists(rgb_src):
            shutil.copy2(rgb_src, rgb_dst)
        else:
            print(f"  [UYARI] RGB bulunamadı: {rgb_src}")


def main():
    parser = argparse.ArgumentParser(description="NTIRE2020 veri ön işleme")
    parser.add_argument(
        "--track",
        type=str,
        default="clean",
        choices=["clean", "realworld"],
        help="RGB track seçimi (varsayılan: clean)",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=".",
        help="Proje kök dizini",
    )
    args = parser.parse_args()

    base = args.base_dir
    track = args.track

    print(f"Track: {track}")
    print(f"Bant indeksleri: {BAND_INDICES}")
    print(f"Train/Val split: {TRAIN_VAL_SPLIT:.0%} / {1 - TRAIN_VAL_SPLIT:.0%}")
    print()

    # Kaynak dizinleri
    train_spectral = os.path.join(base, PATHS["train_spectral"]) if os.path.isdir(os.path.join(base, PATHS["train_spectral"])) else base
    train_rgb_src = os.path.join(base, PATHS[f"train_{track}"]) if os.path.isdir(os.path.join(base, PATHS[f"train_{track}"])) else base
    val_spectral = os.path.join(base, PATHS["val_spectral"]) if os.path.isdir(os.path.join(base, PATHS["val_spectral"])) else base
    val_rgb_src = os.path.join(base, PATHS[f"val_{track}"]) if os.path.isdir(os.path.join(base, PATHS[f"val_{track}"])) else base

    # Kontrol (Sadece train klasörleri zorunlu, val klasörleri opsiyoneldir)
    for d in [train_spectral, train_rgb_src]:
        if not os.path.isdir(d):
            print(f"HATA: Klasör bulunamadı: {d}")
            return
            
    has_val_set = os.path.isdir(val_spectral) and os.path.isdir(val_rgb_src)

    # ============================================================
    # Train .mat dosyalarını listele ve karıştır
    # ============================================================
    all_mat_files = sorted([f for f in os.listdir(train_spectral) if f.endswith(".mat")])
    print(f"Toplam train .mat dosyası: {len(all_mat_files)}")

    random.shuffle(all_mat_files)
    n_train = int(len(all_mat_files) * TRAIN_VAL_SPLIT)

    train_files = all_mat_files[:n_train]
    val_files = all_mat_files[n_train:]
    print(f"Train: {len(train_files)}, Validation: {len(val_files)}")

    # ============================================================
    # Test seti (NTIRE validation — tamamen bağımsız)
    # ============================================================
    test_mat_files = sorted([f for f in os.listdir(val_spectral) if f.endswith(".mat")])
    print(f"Test (bağımsız): {len(test_mat_files)}")
    print()

    # ============================================================
    # İşle
    # ============================================================
    # Train
    process_split(
        train_spectral, train_rgb_src, train_files,
        os.path.join(base, OUTPUT["train_rgb"]),
        os.path.join(base, OUTPUT["train_hsi"]),
        track, "Train",
    )

    # Validation
    process_split(
        train_spectral, train_rgb_src, val_files,
        os.path.join(base, OUTPUT["val_rgb"]),
        os.path.join(base, OUTPUT["val_hsi"]),
        track, "Validation",
    )

    # Test (NTIRE validation set - opsiyonel)
    if has_val_set and test_mat_files:
        process_split(
            val_spectral, val_rgb_src, test_mat_files,
            os.path.join(base, OUTPUT["test_rgb"]),
            os.path.join(base, OUTPUT["test_hsi"]),
            track, "Test",
        )

    # ============================================================
    # Split bilgisini kaydet (tekrarlanabilirlik)
    # ============================================================
    split_info = {
        "seed": SEED,
        "track": track,
        "band_indices": BAND_INDICES,
        "train_val_split": TRAIN_VAL_SPLIT,
        "train_files": sorted([os.path.splitext(f)[0] for f in train_files]),
        "val_files": sorted([os.path.splitext(f)[0] for f in val_files]),
        "test_files": sorted([os.path.splitext(f)[0] for f in test_mat_files]),
    }

    import json
    os.makedirs(os.path.join(base, "data"), exist_ok=True)
    split_path = os.path.join(base, "data", "split_info.json")
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"\nSplit bilgisi kaydedildi: {split_path}")

    # Özet
    print("\n" + "=" * 60)
    print("VERİ ÖN İŞLEME TAMAMLANDI")
    print("=" * 60)
    for label, path in OUTPUT.items():
        full = os.path.join(base, path)
        if os.path.isdir(full):
            count = len(os.listdir(full))
            print(f"  {label}: {count} dosya -> {full}")
    print(f"\nSeçilen bantlar: {BAND_INDICES} (Toplam {len(BAND_INDICES)} bant)")


if __name__ == "__main__":
    main()
