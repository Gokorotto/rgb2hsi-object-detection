"""
PyTorch Dataset sınıfı: RGB → 7 bant HSI.
"""
import os
import glob
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from skimage.transform import resize


class HSIDataset(Dataset):
    """
    RGB-HSI çift veri seti.

    Args:
        rgb_folder: RGB görüntülerinin klasörü (.png / .jpg)
        hsi_folder: 7 bant HSI verilerinin klasörü (.npy)
        target_size: (H, W) hedef boyut
        augment: True ise veri artırma uygula
        preload: True ise tüm veriyi belleğe yükle
    """

    def __init__(
        self,
        rgb_folder: str,
        hsi_folder: str,
        target_size: tuple = (256, 256),
        augment: bool = False,
        preload: bool = False,
    ):
        # RGB ve HSI dosyalarını bul
        rgb_paths = sorted(
            glob.glob(os.path.join(rgb_folder, "*.png"))
            + glob.glob(os.path.join(rgb_folder, "*.jpg"))
        )
        hsi_paths = sorted(glob.glob(os.path.join(hsi_folder, "*.npy")))

        # Dosya adlarına göre eşleştir
        rgb_map = {os.path.splitext(os.path.basename(p))[0]: p for p in rgb_paths}
        hsi_map = {os.path.splitext(os.path.basename(p))[0]: p for p in hsi_paths}

        keys = sorted(set(rgb_map.keys()) & set(hsi_map.keys()))
        if not keys:
            raise ValueError(
                f"Eşleşen dosya bulunamadı!\n"
                f"  RGB klasörü: {rgb_folder} ({len(rgb_paths)} dosya)\n"
                f"  HSI klasörü: {hsi_folder} ({len(hsi_paths)} dosya)"
            )

        self.samples = [(rgb_map[k], hsi_map[k]) for k in keys]
        self.target_size = target_size
        self.augment = augment
        self.preload = preload

        if preload:
            from tqdm import tqdm

            print("Veriler belleğe yükleniyor...")
            self.data = []
            for r, h in tqdm(self.samples, desc="Yükleniyor"):
                img, hsi = self._load_pair(r, h)
                self.data.append((img, hsi))
            print(f"{len(self.data)} örnek yüklendi.")

    def _load_pair(self, rgb_path: str, hsi_path: str):
        """RGB ve HSI çifti yükle ve yeniden boyutlandır."""
        # RGB yükle → float32, [0, 1]
        img = np.array(
            Image.open(rgb_path).convert("RGB").resize(
                (self.target_size[1], self.target_size[0]), Image.BICUBIC
            )
        ).astype(np.float32) / 255.0

        # HSI yükle
        hsi = np.load(hsi_path).astype(np.float32)

        # HSI'yi aynı boyuta getir
        if hsi.shape[0] != self.target_size[0] or hsi.shape[1] != self.target_size[1]:
            hsi = resize(
                hsi,
                (*self.target_size, hsi.shape[2]),
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            ).astype(np.float32)

        return img, hsi

    def __len__(self):
        return len(self.data) if self.preload else len(self.samples)

    def __getitem__(self, idx):
        if self.preload:
            img, hsi = self.data[idx]
            img = img.copy()
            hsi = hsi.copy()
        else:
            rgb_path, hsi_path = self.samples[idx]
            img, hsi = self._load_pair(rgb_path, hsi_path)

        # Veri artırma
        if self.augment:
            # Yatay çevirme (p=0.5)
            if random.random() < 0.5:
                img = img[:, ::-1, :].copy()
                hsi = hsi[:, ::-1, :].copy()
            # Dikey çevirme (p=0.5)
            if random.random() < 0.5:
                img = img[::-1, :, :].copy()
                hsi = hsi[::-1, :, :].copy()
            # 90° döndürme (p=0.5)
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                img = np.rot90(img, k, axes=(0, 1)).copy()
                hsi = np.rot90(hsi, k, axes=(0, 1)).copy()

        # (H, W, C) → (C, H, W) ve tensor'a çevir
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        hsi = torch.from_numpy(hsi.transpose(2, 0, 1)).float()

        return img, hsi
