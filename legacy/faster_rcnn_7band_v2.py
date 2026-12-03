"""LEGACY / EARLY PROTOTYPE (7-band Faster R-CNN ResNet-50-FPN V2 helper).

NOTE: Retained for archival provenance only. The V5 manuscript Faster R-CNN
experiments used ResNet-50-FPN V1 with 31-band inputs, empirical 256-cube
normalization, AdamW(1e-4, wd=5e-4), and LambdaLR linear decay for 30 epochs.
See `stage2_detection/train_fasterrcnn_v1_hsi.py` for the verified V5 script.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class SuperImageFasterRCNN(nn.Module):
    """
    Deney 3 (Super-Image) için Model: 
    7 kanallı HSI tensörünü 1x1 evrişim (conv) ile 3 kanala indirger ve standart Faster R-CNN'e besler.
    """
    def __init__(self, base_model, in_channels=7):
        super().__init__()
        # 1x1 Convolution: 7 Kanalı 3 Kanala Sıkıştırır
        self.channel_reducer = nn.Conv2d(in_channels, 3, kernel_size=1, stride=1, padding=0)
        self.faster_rcnn = base_model

    def forward(self, images, targets=None):
        # Her bir görüntünün kanal sayısını düşür
        reduced_images = [self.channel_reducer(img.unsqueeze(0)).squeeze(0) for img in images]
        return self.faster_rcnn(reduced_images, targets)

def get_faster_rcnn_model(num_classes, in_channels=3, method='baseline'):
    """
    Object Detection Ablasyon Senaryoları İçin Model Üretici
    - num_classes: Sınıf sayısı + 1 (Arkaplan / Background için)
    - in_channels: Giriş kanal sayısı (RGB için 3, HSI için 7)
    - method: 'baseline', 'early_fusion', 'super_image'
    """
    # 1. Pytorch'un en güçlü ve güncel Faster R-CNN modelini yükle (Pretrained COCO ağırlıklarıyla)
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)

    # 2. Classifier Head (Sınıflandırıcı Kafa) Değişimi
    # Kendi sınıf sayımıza (Örn: 5 Sınıf + 1 Background = 6) uyarlıyoruz
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # ========================================================
    # DENEY 1 & LATE FUSION A (3 Kanal)
    # ========================================================
    if in_channels == 3 and method in ['baseline', 'early_fusion']:
        return model

    # ========================================================
    # DENEY 2: Native Modifikasyon (Early Fusion)
    # ========================================================
    elif in_channels > 3 and method == 'early_fusion':
        print(f"[Model] Early Fusion Modu: Giriş katmanı {in_channels} kanala modifiye ediliyor...")
        
        # Orijinal ilk katman: Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        old_conv = model.backbone.body.conv1
        
        # Yeni katman: Conv2d(7, 64, ...)
        new_conv = nn.Conv2d(
            in_channels, 
            old_conv.out_channels, 
            kernel_size=old_conv.kernel_size, 
            stride=old_conv.stride, 
            padding=old_conv.padding, 
            bias=False
        )

        # *** AĞIRLIK TRANSFERİ (WEIGHT TRANSFER) ***
        # Orijinal 3 kanallı ağırlıkları al
        old_weights = old_conv.weight.data # Shape: (64, 3, 7, 7)
        
        # Yeni 7 kanallı ağırlık tensörü oluştur
        new_weights = torch.zeros((old_conv.out_channels, in_channels, *old_conv.kernel_size))
        
        # Ağırlıkları orantılı olarak dağıt (3 kanalın ortalamasını diğer kanallara kopyala vs.)
        # Akademik olarak en düzgün yöntem: RGB ağırlıklarını tekrar edip, kanal sayısına bölerek ölçeklemek.
        for i in range(in_channels):
            # Orijinal RGB (3 kanal) kanallarını sırayla 7 kanala dağıt (Modülo işlemiyle)
            new_weights[:, i, :, :] = old_weights[:, i % 3, :, :] * (3.0 / in_channels)

        new_conv.weight.data = new_weights
        
        # Modelin ilk katmanını yenisiyle değiştir
        model.backbone.body.conv1 = new_conv
        
        # Pytorch'un otomatik Image Normalization kısmı 3 kanala ayarlıdır.
        # Biz 7 kanal verdiğimiz için hata atıyordu. Ortalama ve standart sapmayı 7 kanala uzatıyoruz.
        new_mean = [0.485] * in_channels
        new_std = [0.229] * in_channels
        model.transform.image_mean = new_mean
        model.transform.image_std = new_std
        
        return model

    # ========================================================
    # DENEY 3: Super-Image (Kanal Sıkıştırma / PCA Benzeri)
    # ========================================================
    elif in_channels > 3 and method == 'super_image':
        print(f"[Model] Super-Image Modu: {in_channels} kanal -> 3 kanala indirgeyen 1x1 Conv eklendi.")
        # Modeli sarmalayıp (wrapper) döndürüyoruz
        wrapper_model = SuperImageFasterRCNN(model, in_channels=in_channels)
        return wrapper_model

    else:
        raise ValueError(f"Geçersiz konfigürasyon: in_channels={in_channels}, method={method}")
