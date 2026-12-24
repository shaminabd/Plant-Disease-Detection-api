"""Pretrained backbones (ImageNet) used as fixed feature extractors."""
import hashlib
import pickle
from pathlib import Path

import timm
import torch
from timm.data import create_transform, resolve_data_config

BASE = "https://github.com/huggingface/pytorch-image-models/releases/download"
BACKBONES = {
    "resnet50": ("resnet50", f"{BASE}/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth"),
    "efficientnet_b0": ("efficientnet_b0", f"{BASE}/v0.1-weights/efficientnet_b0_ra-3dd342df.pth"),
    "mobilenetv3_large": ("mobilenetv3_large_100",
                          f"{BASE}/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth"),
}


def weights_path(name: str, weights_dir: Path) -> Path:
    return Path(weights_dir) / BACKBONES[name][1].rsplit("/", 1)[-1]


def load_checked(path: Path):
    """Load a release checkpoint only if its SHA-256 matches the prefix in the file name."""
    expected = path.stem.rsplit("-", 1)[-1]
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected):
        raise RuntimeError(f"checksum mismatch: {path.name}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        # older checkpoint format; safe to unpickle only because the checksum matched
        return torch.load(path, map_location="cpu", weights_only=False)


def build(name: str, weights_dir: Path):
    """Return (backbone without classifier, preprocessing transform)."""
    model = timm.create_model(BACKBONES[name][0], pretrained=False)
    path = weights_path(name, weights_dir)
    state = load_checked(path)
    model.load_state_dict(state)
    model.reset_classifier(0)
    model.eval()
    cfg = resolve_data_config({}, model=model)
    return model, create_transform(**cfg, is_training=False)
