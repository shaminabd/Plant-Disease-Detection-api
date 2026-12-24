"""Export backbone + linear head to ONNX, check parity (M6) and CPU time (NFR-01).

Usage: python -m ml.poc.export --data data --results ml/poc/results --model mobilenetv3_large
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .experiment import open_rgb
from .model import build
from .predict import preprocess


class Classifier(torch.nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("w", torch.tensor(head["w"], dtype=torch.float32))
        self.register_buffer("b", torch.tensor(head["b"], dtype=torch.float32))
        self.temperature = float(head["temperature"])

    def forward(self, x):
        logits = self.backbone(x) @ self.w.T + self.b
        return torch.softmax(logits / self.temperature, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="ml/poc/results")
    ap.add_argument("--model", default="mobilenetv3_large")
    ap.add_argument("--sample", type=int, default=200)
    a = ap.parse_args()
    data, res = Path(a.data), Path(a.results)
    head = np.load(res / f"{a.model}_head.npz")
    backbone, tf = build(a.model, data / "weights")
    net = Classifier(backbone, head).eval()
    onnx_path = data / f"{a.model}.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), str(onnx_path), input_names=["image"],
                      output_names=["probs"], dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}},
                      opset_version=17, dynamo=False)
    resize = next(t for t in tf.transforms if type(t).__name__ == "Resize").size
    resize = resize if isinstance(resize, int) else min(resize)
    (data / f"{a.model}.meta.json").write_text(json.dumps(
        {"resize": resize, "classes": [str(c) for c in head["classes"]]}))

    split = json.loads((res / "split.json").read_text())["test"]
    files = [data / p for p in split[:: max(1, len(split) // a.sample)][: a.sample]]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    same, same_pre, t_onnx, t_torch = 0, 0, [], []
    for i, f in enumerate(files):
        x = tf(open_rgb(f)).unsqueeze(0)
        t0 = time.perf_counter()
        p1 = sess.run(None, {"image": x.numpy()})[0]
        t1 = time.perf_counter()
        with torch.inference_mode():
            p2 = net(x).numpy()
        t2 = time.perf_counter()
        same += int(p1.argmax() == p2.argmax())
        p3 = sess.run(None, {"image": preprocess(open_rgb(f), resize)})[0]
        same_pre += int(p3.argmax() == p2.argmax())
        if i:  # the first call is warm-up
            t_onnx.append((t1 - t0) * 1000)
            t_torch.append((t2 - t1) * 1000)
    out = {"model": a.model, "images": len(files), "same_top1": same,
           "same_top1_serving_preprocessing": same_pre,
           "onnx_ms_median": round(float(np.median(t_onnx)), 1),
           "onnx_ms_p95": round(float(np.percentile(t_onnx, 95)), 1),
           "torch_ms_median": round(float(np.median(t_torch)), 1),
           "cpu": platform.machine(), "note": "model time only, no upload or heatmap"}
    (res / "onnx.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
