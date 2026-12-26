import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from timm.data import resolve_data_config

from backend.app.diagnosis.checks import MIN_SIDE, load_image
from backend.app.diagnosis.classifier import Classifier, preprocess
from backend.app.diagnosis.gradcam import Explainer
from ml.poc.model import BACKBONES

from .train import network


class Served(torch.nn.Module):
    def __init__(self, net, temperature):
        super().__init__()
        self.net, self.temperature = net, temperature

    def forward(self, x):
        return torch.softmax(self.net(x) / self.temperature, dim=1)


def main():
    ap = argparse.ArgumentParser(description="Install a trained model into the backend: ONNX for predictions, PyTorch weights for Grad-CAM.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="ml/training/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--sample", type=int, default=200)
    a = ap.parse_args()
    models, results = Path(a.models_dir), Path(a.results)
    info = json.loads((models / f"{a.model}.train.json").read_text())
    weights = models / f"{a.model}.pt"
    net = network(info["backbone"], len(info["classes"]) + 1)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    cfg = resolve_data_config({}, model=net)
    served = Served(net, info["temperature"]).eval()
    torch.onnx.export(served, torch.zeros(1, 3, info["size"], info["size"]), str(models / "classifier.onnx"),
                      input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}},
                      opset_version=17, dynamo=False)
    shutil.copyfile(weights, models / "classifier.pt")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:8]
    (models / "classifier.json").write_text(json.dumps({
        "version": f"{a.model}-{digest}", "timm_name": BACKBONES[info["backbone"]][0],
        "classes": info["classes"], "threshold": info["threshold"],
        "size": info["size"], "mean": cfg["mean"], "std": cfg["std"]}, indent=1))

    classifier = Classifier(models)
    explainer = Explainer(models, classifier.meta)
    lab = json.loads((results / "split.json").read_text())["test"]
    field = [f for f, _ in json.loads((Path(a.data) / "wild" / "split.json").read_text())["test"]]
    field = [f for f in field if min(Image.open(Path(a.data) / f).size) >= MIN_SIDE]
    half = a.sample // 2
    test = lab[:: len(lab) // half][:half] + field[:: len(field) // half][:half]
    files = test
    same, difference, t_onnx, t_torch, t_cam = 0, 0.0, [], [], []
    for f in files:
        img = load_image((Path(a.data) / f).read_bytes())
        t0 = time.perf_counter()
        p = classifier.probabilities(img)
        t1 = time.perf_counter()
        with torch.inference_mode():
            q = served(torch.from_numpy(preprocess(img, classifier.meta)))[0].numpy()
        t2 = time.perf_counter()
        explainer.heatmap_png(img, int(p[:-1].argmax()))
        t3 = time.perf_counter()
        same += int(p.argmax() == q.argmax())
        difference = max(difference, float(np.abs(p - q).max()))
        for times, ms in ((t_onnx, t1 - t0), (t_torch, t2 - t1), (t_cam, t3 - t2)):
            times.append(ms * 1000)

    def stat(times):
        return {"median": round(float(np.median(times[1:])), 1),
                "p95": round(float(np.percentile(times[1:], 95)), 1)}
    out = {"model": a.model, "version": classifier.version, "images": len(files),
           "same_top1": same, "largest_probability_difference": round(difference, 6),
           "ms_onnx": stat(t_onnx), "ms_torch": stat(t_torch), "ms_heatmap": stat(t_cam),
           "cpu": platform.machine(), "cpu_count": os.cpu_count(),
           "note": "single photo, CPU, with preprocessing, without upload and storage"}
    (results / "export.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
