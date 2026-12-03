"""AUXILIARY COLAB MODEL HELPER (early cyclic ImageNet normalization prototype).

NOTE: For the verified V5 Faster R-CNN (V1) 31-channel training/evaluation
protocol with empirical 256-cube normalization, see
`stage2_detection/train_fasterrcnn_v1_hsi.py`.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_faster_rcnn_model(num_classes=21, in_channels=31, pretrained=True):
    """
    Faster R-CNN (ResNet-50-FPN) modelini esnek kanal sayısı (3, 7 veya 31 kanal) için dinamik ilklendirir.
    in_channels != 3 durumunda:
      1. GeneralizedRCNNTransform image_mean ve image_std dizileri in_channels boyutuna adapte edilir.
      2. backbone.body.conv1 katmanı in_channels kanal kabul edecek şekilde genişletilir.
    """
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)

    if in_channels != 3:
        mean_3ch = [0.485, 0.456, 0.406]
        std_3ch = [0.229, 0.224, 0.225]
        
        # Mean ve Std dizilerini in_channels boyutuna göre esnek genişletme
        hsi_mean = (mean_3ch * ((in_channels + 2) // 3))[:in_channels]
        hsi_std = (std_3ch * ((in_channels + 2) // 3))[:in_channels]
        
        model.transform.image_mean = hsi_mean
        model.transform.image_std = hsi_std

        # ResNet-50 conv1 katmanının kanal genişletilmesi
        old_conv1 = model.backbone.body.conv1
        new_conv1 = nn.Conv2d(
            in_channels,
            old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None
        )
        
        with torch.no_grad():
            old_weights = old_conv1.weight # [64, 3, 7, 7]
            repeat_factor = (in_channels + 2) // 3
            expanded_weights = old_weights.repeat(1, repeat_factor, 1, 1)[:, :in_channels, :, :]
            new_conv1.weight.copy_(expanded_weights * (3.0 / float(in_channels)))
            
        model.backbone.body.conv1 = new_conv1

    # Sınıflandırıcı Kafası (FastRCNNPredictor)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model

def get_yolo11_model(model_size="s", in_channels=3):
    try:
        from ultralytics import YOLO
        model = YOLO(f"yolo11{model_size}.pt")
        if in_channels != 3:
            first_layer = model.model.model[0].conv
            new_first_layer = nn.Conv2d(
                in_channels, first_layer.out_channels,
                kernel_size=first_layer.kernel_size,
                stride=first_layer.stride,
                padding=first_layer.padding,
                bias=first_layer.bias is not None
            )
            with torch.no_grad():
                repeat_factor = (in_channels + 2) // 3
                expanded_weights = first_layer.weight.repeat(1, repeat_factor, 1, 1)[:, :in_channels, :, :]
                new_first_layer.weight.copy_(expanded_weights * (3.0 / float(in_channels)))
            model.model.model[0].conv = new_first_layer
        return model
    except Exception as e:
        print(f"⚠️ YOLO11 adaptör uyarısı ({e}).")
        return None

def get_rtdetr_model(model_size="l", in_channels=3):
    try:
        from ultralytics import RTDETR
        model = RTDETR(f"rtdetr-{model_size}.pt")
        if in_channels != 3:
            stem = model.model.model[0]
            if hasattr(stem, 'conv'):
                first_layer = stem.conv
            elif hasattr(stem, 'stem1') and hasattr(stem.stem1, 'conv'):
                first_layer = stem.stem1.conv
            else:
                first_layer = stem

            new_first_layer = nn.Conv2d(
                in_channels, first_layer.out_channels,
                kernel_size=first_layer.kernel_size,
                stride=first_layer.stride,
                padding=first_layer.padding,
                bias=first_layer.bias is not None
            )
            with torch.no_grad():
                repeat_factor = (in_channels + 2) // 3
                expanded_weights = first_layer.weight.repeat(1, repeat_factor, 1, 1)[:, :in_channels, :, :]
                new_first_layer.weight.copy_(expanded_weights * (3.0 / float(in_channels)))
                if first_layer.bias is not None:
                    new_first_layer.bias.copy_(first_layer.bias)

            if hasattr(stem, 'conv'):
                stem.conv = new_first_layer
            elif hasattr(stem, 'stem1'):
                stem.stem1.conv = new_first_layer
            if hasattr(model.model, 'yaml'):
                model.model.yaml['ch'] = in_channels
        return model
    except Exception as e:
        print(f"⚠️ RT-DETR adaptör uyarısı ({e}).")
        return None

if __name__ == "__main__":
    m_rcnn = get_faster_rcnn_model(in_channels=7)
    print(f"✅ Faster R-CNN 7-Kanal Normalizasyon Mean Uzunluğu: {len(m_rcnn.transform.image_mean)}")
