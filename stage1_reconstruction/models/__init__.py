from typing import Dict, Type

from .awan import AWAN
from .convmixer import ConvMixer
from .hdnet import HDNet
from .hscnn import HSCNN
from .mamba import HSIMamba
from .mst import MST
from .nafnet import NAFNet
from .restormer import Restormer
from .swinir import SwinIR
from .uformer import Uformer
from .unet import UNet

# stage 1 model registry
MODEL_REGISTRY: Dict[str, Type] = {
    # cnn
    "hscnn": HSCNN,
    "hscnn_wide": lambda **kw: HSCNN(base=128, **kw),
    "hscnn_large": lambda **kw: HSCNN(num_res=16, **kw),
    "hscnn_deep_wide": lambda **kw: HSCNN(num_res=16, base=128, **kw),
    "unet": UNet,
    "hdnet": HDNet,  # single-res conv + spatial-channel gating
    "convmixer": ConvMixer,
    # attention / gated
    "awan": AWAN,  # no css prior
    "awan_large": lambda **kw: AWAN(base=96, num_blocks=12, **kw),
    "nafnet": NAFNet,
    "nafnet_small": lambda **kw: NAFNet(dim=48, num_blocks=8, **kw),
    "nafnet_large": lambda **kw: NAFNet(dim=96, num_blocks=8, **kw),
    # transformer
    "restormer_small": lambda **kw: Restormer(dim=48, num_blocks=4, num_heads=4, **kw),
    "restormer": lambda **kw: Restormer(dim=64, num_blocks=4, num_heads=4, **kw),
    "restormer_large": lambda **kw: Restormer(dim=96, num_blocks=6, num_heads=8, **kw),
    "mst": MST,
    "mst_small": lambda **kw: MST(dim=48, num_blocks=4, **kw),
    "mst_large": lambda **kw: MST(dim=96, num_blocks=6, **kw),
    "swinir": SwinIR,
    "uformer": Uformer,
    # state-space approximation (pure-pytorch cumsum)
    "mamba": HSIMamba,
}


def available_models():
    return sorted(MODEL_REGISTRY.keys())


def create_model(name: str, **kwargs):
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{name}', available: {available_models()}")
    return MODEL_REGISTRY[key](**kwargs)
