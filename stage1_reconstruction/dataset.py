import glob
import os
import random

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize
from torch.utils.data import Dataset


# paired rgb (.png/.jpg) and 31-band hsi (.npy) dataset
class HSIDataset(Dataset):
    def __init__(self, rgb_folder, hsi_folder, target_size=(128, 128), augment=False, preload=False):
        rgb_paths = sorted(glob.glob(os.path.join(rgb_folder, "*.png")) + glob.glob(os.path.join(rgb_folder, "*.jpg")))
        hsi_paths = sorted(glob.glob(os.path.join(hsi_folder, "*.npy")))

        rgb_map = {os.path.splitext(os.path.basename(p))[0]: p for p in rgb_paths}
        hsi_map = {os.path.splitext(os.path.basename(p))[0]: p for p in hsi_paths}
        if not rgb_map or set(rgb_map) != set(hsi_map):
            only_rgb = sorted(set(rgb_map) - set(hsi_map))[:5]
            only_hsi = sorted(set(hsi_map) - set(rgb_map))[:5]
            raise ValueError(f"unmatched rgb/hsi pairs in {rgb_folder} and {hsi_folder} (only_rgb={only_rgb}, only_hsi={only_hsi})")
        keys = sorted(rgb_map)

        self.samples = [(rgb_map[k], hsi_map[k]) for k in keys]
        self.target_size = target_size
        self.augment = augment
        self.preload = preload

        if preload:
            self.data = [self._load_pair(r, h) for r, h in self.samples]

    def _load_pair(self, rgb_path, hsi_path):
        img = np.array(
            Image.open(rgb_path).convert("RGB").resize((self.target_size[1], self.target_size[0]), Image.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        hsi = np.load(hsi_path).astype(np.float32)

        if hsi.shape[:2] != tuple(self.target_size):
            hsi = resize(hsi, (*self.target_size, hsi.shape[2]), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
        return img, hsi

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, hsi = self.data[idx] if self.preload else self._load_pair(*self.samples[idx])
        img, hsi = img.copy(), hsi.copy()

        # random flips + 90-deg rotations
        if self.augment:
            if random.random() < 0.5:
                img, hsi = np.flip(img, axis=1).copy(), np.flip(hsi, axis=1).copy()
            if random.random() < 0.5:
                img, hsi = np.flip(img, axis=0).copy(), np.flip(hsi, axis=0).copy()
            k = random.randint(0, 3)
            if k:
                img, hsi = np.rot90(img, k).copy(), np.rot90(hsi, k).copy()

        # hwc -> chw
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(hsi).permute(2, 0, 1)
