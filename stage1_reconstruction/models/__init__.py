"""
Model registry and helper factory for hyperspectral reconstruction.
"""
from typing import Dict, Type

from .hscnn import HSCNN
from .unet import UNet
from .uformer import Uformer
from .awan import AWAN
from .restormer import Restormer
from .mst import MST
from .nafnet import NAFNet
from .swinir import SwinIR
from .convmixer import ConvMixer
from .mamba import HSIMamba
from .hdnet import HDNet

MODEL_REGISTRY: Dict[str, Type] = {
    # === CNN ===
    "hscnn": HSCNN,                                             # Base: 4 res, 64 base
    "unet": UNet,
    "hdnet": HDNet,                                              # Hierarchical CNN
    # === Attention CNN ===
    "awan": AWAN,                                                # Base: 64 base, 8 blocks
    # === Transformer ===
    "restormer": Restormer,                                      # Base: dim=64, 4 blocks
    "mst": MST,                                                  # Base: dim=64, 4 blocks
    "uformer": Uformer,
    "swinir": SwinIR,                                            # Window-based Transformer
    # === Activation-Free ===
    "nafnet": NAFNet,                                            # Base: dim=64, 8 blocks
    # === Yeni Paradigmalar (Aşama 6) ===
    "convmixer": ConvMixer,                                      # Pure MLP/Conv, No Attention
    "mamba": HSIMamba,                                           # State Space Model (SSM)
    # === HSCNN Kapasite Varyantları ===
    "hscnn_large": lambda **kwargs: HSCNN(num_res=16, **kwargs), # Deep: 16 res, 64 base
    "hscnn_wide": lambda **kwargs: HSCNN(base=128, **kwargs),    # Wide: 4 res, 128 base
    "hscnn_deep_wide": lambda **kwargs: HSCNN(num_res=16, base=128, **kwargs), # Deep+Wide
    # === Restormer Kapasite Varyantları ===
    "restormer_small": lambda **kwargs: Restormer(dim=48, num_blocks=4, num_heads=4, **kwargs),
    "restormer_large": lambda **kwargs: Restormer(dim=96, num_blocks=6, num_heads=8, **kwargs),
    # === MST Kapasite Varyantları ===
    "mst_small": lambda **kwargs: MST(dim=48, num_blocks=4, **kwargs),
    "mst_large": lambda **kwargs: MST(dim=96, num_blocks=6, **kwargs),
    # === AWAN Kapasite Varyantları ===
    "awan_large": lambda **kwargs: AWAN(base=96, num_blocks=12, **kwargs),
    # === NAFNet Kapasite Varyantları ===
    "nafnet_small": lambda **kwargs: NAFNet(dim=48, num_blocks=8, **kwargs),
    "nafnet_large": lambda **kwargs: NAFNet(dim=96, num_blocks=8, **kwargs),
}


def available_models():
    """Return sorted list of available model names."""
    return sorted(MODEL_REGISTRY.keys())


def create_model(name: str, **kwargs):
    """
    Factory that instantiates a model by name.

    Args:
        name: Model identifier (case-insensitive).
        **kwargs: Extra keyword arguments forwarded to model constructor.
    """
    key = name.lower()
    
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {available_models()}")
    return MODEL_REGISTRY[key](**kwargs)


