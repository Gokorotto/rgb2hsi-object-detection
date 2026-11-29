import os
import numpy as np
import torch
from torch.utils.data import Dataset

class HSIDetectionDataset(Dataset):
    """
    Özel (Custom) HSI Nesne Tespiti Veri Yükleyicisi
    .npy formatındaki çok kanallı görüntüleri ve YOLO .txt formatındaki etiketleri okur.
    """
    def __init__(self, images_dir, labels_dir, transform=None):
        """
        images_dir: .npy dosyalarının bulunduğu klasör (Örn: data/coco_hsi_yolo/images/train)
        labels_dir: .txt dosyalarının bulunduğu klasör (Örn: data/coco_hsi_yolo/labels/train)
        transform: PyTorch veya Albumentations veri artırma (augmentation) fonksiyonları
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        
        # Sadece .npy ve .jpg uzantılı dosyaları al
        self.image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.npy', '.jpg', '.png'))])
        
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        # Dosya isimlerini ayarla
        img_filename = self.image_files[idx]
        base_name = os.path.splitext(img_filename)[0]
        label_filename = base_name + ".txt"
        
        img_path = os.path.join(self.images_dir, img_filename)
        label_path = os.path.join(self.labels_dir, label_filename)
        
        # 1. Görüntüyü Oku (.npy veya .jpg)
        if img_path.endswith('.npy'):
            image = np.load(img_path)
            # Eğer dönüşüm uygulanacaksa
            if self.transform:
                image = image.transpose(1, 2, 0)
                image = self.transform(image)
            else:
                image = torch.from_numpy(image).float()
        else:
            from PIL import Image
            image = Image.open(img_path).convert("RGB")
            image = np.array(image)
            image = image.transpose(2, 0, 1) # (H, W, C) -> (C, H, W)
            image = torch.from_numpy(image).float() / 255.0 # Normalize 0-1
        

        # 2. YOLO Etiketlerini Oku
        boxes = []
        labels = []
        
        # Faster R-CNN bbox formatı: [x_min, y_min, x_max, y_max] (Mutlak Piksel Değerleri)
        # Sınıf ID formatı: 0 = Background, 1-5 = Nesneler
        _, h, w = image.shape
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        # Faster R-CNN 0. sınıfı arkaplan (background) olarak kullanır.
                        # Bizim YOLO sınıflarımız 0-4 arasıydı, bunları 1-5 arasına kaydırıyoruz.
                        labels.append(class_id + 1) 
                        
                        # YOLO formatı: x_center, y_center, width, height (normalize edilmiş)
                        x_c, y_c, box_w, box_h = map(float, parts[1:])
                        
                        # Geri mutlak piksellere (xyxy) çevir
                        x_min = (x_c - box_w / 2.0) * w
                        y_min = (y_c - box_h / 2.0) * h
                        x_max = (x_c + box_w / 2.0) * w
                        y_max = (y_c + box_h / 2.0) * h
                        
                        boxes.append([x_min, y_min, x_max, y_max])
        
        # Eğer resimde nesne yoksa boş tensör dön
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            
        # Pytorch formatında döndür
        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])
        
        return image, target
