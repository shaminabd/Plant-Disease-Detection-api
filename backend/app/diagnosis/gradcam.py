import io
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from .classifier import preprocess


class Explainer:
    def __init__(self, model_dir: Path, meta: dict):
        self.meta = meta
        self.model = timm.create_model(meta["timm_name"], pretrained=False,
                                       num_classes=len(meta["classes"]) + 1)
        self.model.load_state_dict(torch.load(model_dir / "classifier.pt", map_location="cpu",
                                              weights_only=True))
        self.model.eval().requires_grad_(False)

    def cam(self, img: Image.Image, class_index: int) -> np.ndarray:
        x = torch.from_numpy(preprocess(img, self.meta))
        with torch.enable_grad():
            features = self.model.forward_features(x).detach().requires_grad_(True)
            score = self.model.forward_head(features)[0, class_index]
            gradient, = torch.autograd.grad(score, features)
        weights = gradient.mean((2, 3), keepdim=True)
        cam = torch.relu((weights * features).sum(1))[0].detach().numpy()
        return cam / cam.max() if cam.max() > 0 else cam

    def heatmap_png(self, img: Image.Image, class_index: int) -> bytes:
        cam = Image.fromarray(self.cam(img, class_index).astype(np.float32))
        cam = np.clip(np.asarray(cam.resize(img.size, Image.BICUBIC)), 0, 1)
        rgba = np.zeros((img.height, img.width, 4), np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = (220 * (1 - cam)).astype(np.uint8)
        rgba[..., 3] = (190 * cam).astype(np.uint8)
        out = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(out, "PNG")
        return out.getvalue()
