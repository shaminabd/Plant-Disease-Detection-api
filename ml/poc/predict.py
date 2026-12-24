"""Core scenario of the proof of concept: one photo in, top-3 diagnosis or 'retake' out.

Usage: python -m ml.poc.predict leaf.jpg --model-file data/mobilenetv3_large.onnx
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .core import THRESHOLD, InvalidImage, decide, load_image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image, resize: int) -> np.ndarray:
    """Resize the short side, crop the centre 224x224, normalise (ImageNet statistics)."""
    w, h = img.size
    scale = resize / min(w, h)
    img = img.resize((max(resize, int(w * scale)), max(resize, int(h * scale))), Image.BICUBIC)
    left, top = round((img.width - 224) / 2), round((img.height - 224) / 2)
    x = np.asarray(img.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]


class Diagnoser:
    def __init__(self, model_file, threshold: float = THRESHOLD):
        path = Path(model_file)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        self.classes, self.resize = meta["classes"], meta["resize"]
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.threshold = threshold

    def __call__(self, data: bytes) -> dict:
        x = preprocess(load_image(data), self.resize)
        probs = self.session.run(None, {"image": x})[0][0]
        return decide(probs, self.classes, self.threshold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model-file", default="data/mobilenetv3_large.onnx")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    try:
        out = Diagnoser(a.model_file, threshold=a.threshold)(Path(a.image).read_bytes())
    except InvalidImage as exc:
        print(json.dumps({"status": "invalid", "reason": str(exc)}))
        sys.exit(2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
