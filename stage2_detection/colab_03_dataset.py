import os
from hsi_pipeline import validate_tensor, require_complete, voc_splits
import xml.etree.ElementTree as ET
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F
import random

VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
)
CLASS_TO_IDX = {cls_name: i + 1 for i, cls_name in enumerate(VOC_CLASSES)}

class PascalVOC31ChDataset(Dataset):
    def __init__(self, voc_root, hsi_dir=None, image_set="train", is_hsi=False, img_size=(512, 512)):
        self.voc_root = voc_root
        self.hsi_dir = hsi_dir
        self.image_set = image_set
        self.is_hsi = is_hsi
        self.img_size = img_size

        self.img_dir = os.path.join(voc_root, "JPEGImages")
        self.anno_dir = os.path.join(voc_root, "Annotations")
        
        splits = voc_splits(voc_root)
        if image_set not in splits:
            raise ValueError('Only official train/val splits supported')
        self.image_ids = splits[image_set]
        if is_hsi:
            require_complete(hsi_dir, sum(splits.values(), []), self.img_dir)

    def __len__(self):
        return len(self.image_ids)

    def _parse_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        boxes = []
        labels = []

        for obj in root.findall("object"):
            difficult = int(obj.find("difficult").text) if obj.find("difficult") is not None else 0
            if difficult == 1 and self.image_set == "train":
                continue

            name = obj.find("name").text.lower().strip()
            if name not in CLASS_TO_IDX:
                continue

            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text) - 1.0
            ymin = float(bndbox.find("ymin").text) - 1.0
            xmax = float(bndbox.find("xmax").text) - 1.0
            ymax = float(bndbox.find("ymax").text) - 1.0

            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(CLASS_TO_IDX[name])

        return torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.as_tensor(labels, dtype=torch.int64)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        xml_path = os.path.join(self.anno_dir, f"{img_id}.xml")
        boxes, labels = self._parse_xml(xml_path)

        rgb_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        with Image.open(rgb_path) as source:
            pil_img = source.convert('RGB')
        if self.is_hsi:
            hsi_path = os.path.join(self.hsi_dir, f"{img_id}.pt")
            img_tensor = torch.load(hsi_path, map_location='cpu', weights_only=True)
            validate_tensor(img_tensor, (pil_img.height, pil_img.width))
            img_tensor = img_tensor.float()
        else:
            img_tensor = F.to_tensor(pil_img)

        # Resizing / Padding
        _, orig_h, orig_w = img_tensor.shape
        target_h, target_w = self.img_size

        if (orig_h, orig_w) != (target_h, target_w):
            img_tensor = F.resize(img_tensor, [target_h, target_w], antialias=True)
            if len(boxes) > 0:
                scale_x = target_w / float(orig_w)
                scale_y = target_h / float(orig_h)
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y

        # Data Augmentation (Random Horizontal Flip)
        if self.image_set == "train" and random.random() > 0.5:
            img_tensor = F.hflip(img_tensor)
            if len(boxes) > 0:
                boxes[:, [0, 2]] = target_w - boxes[:, [2, 0]]

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])
        target["area"] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.zeros(0)
        target["iscrowd"] = torch.zeros(len(boxes), dtype=torch.int64)

        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

def get_voc_dataloader(voc_root, hsi_dir=None, image_set="train", is_hsi=False, batch_size=4, num_workers=2):
    dataset = PascalVOC31ChDataset(voc_root=voc_root, hsi_dir=hsi_dir, image_set=image_set, is_hsi=is_hsi)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(image_set == "train"),
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    return dataloader
