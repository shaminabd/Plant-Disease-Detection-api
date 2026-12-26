import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from ..catalog import crop_of

LEAST_SHARE = 0.01


def preprocess(img: Image.Image, meta: dict) -> np.ndarray:
    side = meta["size"]
    x = np.asarray(img.resize((side, side), Image.BICUBIC), dtype=np.float32) / 255
    x = (x - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
    return x.transpose(2, 0, 1)[None]


def decide(probs, classes: list[str], threshold: float, crop: str | None = None,
           least_share: float = LEAST_SHARE) -> dict:
    p = np.asarray(probs, dtype=float)[: len(classes)]
    if len(probs) > len(classes) and probs[-1] > p.max():
        return {"status": "retake", "reason": "not_a_leaf", "top3": []}
    if crop:
        p = np.where([crop_of(c) == crop for c in classes], p, 0)
        if p.sum() < least_share:
            return {"status": "retake", "reason": "other_crop", "top3": []}
        p = p / p.sum()
    best = [i for i in np.argsort(p)[::-1][:3] if not crop or crop_of(classes[i]) == crop]
    top3 = [{"class": classes[i], "confidence": round(float(p[i]), 4)} for i in best]
    if p[best[0]] < threshold:
        return {"status": "retake", "reason": "low_confidence", "top3": top3}
    return {"status": "ok", "reason": None, "top3": top3}


class Classifier:
    def __init__(self, model_dir: Path):
        self.meta = json.loads((model_dir / "classifier.json").read_text())
        self.session = ort.InferenceSession(str(model_dir / "classifier.onnx"),
                                            providers=["CPUExecutionProvider"])

    @property
    def version(self) -> str:
        return self.meta["version"]

    def probabilities(self, img: Image.Image) -> np.ndarray:
        return self.session.run(None, {"image": preprocess(img, self.meta)})[0][0]
