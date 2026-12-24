"""Lab-to-field experiment (risk R1): linear classifier on frozen ImageNet features.

Usage: python -m ml.poc.experiment --data data --out ml/poc/results
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .core import PLANTDOC_MAP, leaf_group, sha1, split_groups
from .model import BACKBONES, build

EXT = {".jpg", ".jpeg", ".png"}


def open_rgb(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


class Photos(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(open_rgb(self.paths[i]))


def features(model, tf, paths):
    loader = torch.utils.data.DataLoader(Photos(paths, tf), batch_size=32, num_workers=2)
    with torch.inference_mode():
        return np.concatenate([model(x).numpy() for x in loader])


def softmax(z, t=1.0):
    z = z / t
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    total = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def scores(p, y, seed=42, boot=1000):
    pred = p.argmax(1)
    labels = np.unique(y)
    rng = np.random.default_rng(seed)
    accs = [(pred[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(boot))]
    return {"n": int(len(y)), "classes": int(len(labels)),
            "accuracy": float(accuracy_score(y, pred)),
            "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "top3_accuracy": float(np.mean([y[i] in np.argsort(p[i])[-3:] for i in range(len(y))])),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro")),
            "ece": ece(p, y)}


def threshold_table(p, y, values=(0.3, 0.5, 0.6, 0.7, 0.8, 0.9)):
    conf, ok = p.max(1), p.argmax(1) == y
    return [{"threshold": t, "answered": float((conf >= t).mean()),
             "accuracy_of_answered": float(ok[conf >= t].mean()) if (conf >= t).any() else None}
            for t in values]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="ml/poc/results")
    ap.add_argument("--models", nargs="*", default=list(BACKBONES))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    color = data / "pv" / "raw" / "color"
    classes = sorted(d.name for d in color.iterdir() if d.is_dir())
    index = {c: i for i, c in enumerate(classes)}
    leaf_map = json.loads((data / "pv" / "leaf-map.json").read_text())
    rows = [(str(f), c, leaf_group(f.name, leaf_map, c))
            for c in classes for f in sorted((color / c).iterdir()) if f.suffix.lower() in EXT]
    split = split_groups(rows)

    field, hashes, skipped = [], set(), 0
    for part in ("train", "test"):
        for folder in sorted((data / "plantdoc" / part).iterdir()):
            cls = PLANTDOC_MAP.get(folder.name)
            if cls is None:
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in EXT:
                    continue
                try:
                    open_rgb(f)
                except OSError:
                    skipped += 1
                    continue
                h = sha1(f.read_bytes())
                if h in hashes:
                    skipped += 1
                    continue
                hashes.add(h)
                field.append((str(f), cls))

    lab_hashes = {sha1(Path(r[0]).read_bytes()) for r in rows}
    groups = {k: {r[2] for r in v} for k, v in split.items()}
    info = {"classes": len(classes), "lab_images": len(rows),
            "split": {k: len(v) for k, v in split.items()},
            "leaf_groups_shared_between_parts": len(groups["train"] & groups["test"])
            + len(groups["train"] & groups["val"]) + len(groups["val"] & groups["test"]),
            "photos_without_leaf_record": sum(":::file:" in r[2] for r in rows),
            "field_images": len(field), "field_skipped_broken_or_duplicate": skipped,
            "field_identical_to_lab": len(hashes & lab_hashes),
            "cpu": platform.processor() or platform.machine(),
            "lab_per_class_max": 150, "torch": torch.__version__,
            "seed": 42}
    (out / "data.json").write_text(json.dumps(info, indent=2))
    (out / "split.json").write_text(json.dumps(
        {k: sorted(str(Path(r[0]).relative_to(data)) for r in v) for k, v in split.items()}))
    print(info)

    y = {k: np.array([index[r[1]] for r in v]) for k, v in split.items()}
    yf = np.array([index[r[1]] for r in field])
    for name in a.models:
        start = time.time()
        model, tf = build(name, data / "weights")
        x = {k: features(model, tf, [r[0] for r in v]) for k, v in split.items()}
        xf = features(model, tf, [r[0] for r in field])
        mean, std = x["train"].mean(0), x["train"].std(0) + 1e-6
        norm = lambda m: (m - mean) / std
        best = None
        for c in (0.001, 0.01, 0.1):
            clf = LogisticRegression(C=c, max_iter=300).fit(norm(x["train"]), y["train"])
            acc = clf.score(norm(x["val"]), y["val"])
            if best is None or acc > best[0]:
                best = (acc, c, clf)
        _, c, clf = best
        logits = lambda m: clf.decision_function(norm(m))
        temps = np.linspace(0.5, 5, 91)
        temp = float(min(temps, key=lambda t: nll(softmax(logits(x["val"]), t), y["val"])))
        p_val, p_lab, p_field = (softmax(logits(m), temp) for m in (x["val"], x["test"], xf))
        res = {"model": name, "C": c, "temperature": temp,
               "val": scores(p_val, y["val"]), "lab_test": scores(p_lab, y["test"]), "field": scores(p_field, yf),
               "threshold_val": threshold_table(p_val, y["val"]),
               "threshold_field": threshold_table(p_field, yf),
               "minutes": round((time.time() - start) / 60, 1)}
        (out / f"{name}.json").write_text(json.dumps(res, indent=2))
        # linear head written as weights and bias over raw features
        np.savez(out / f"{name}_head.npz", w=clf.coef_ / std, b=clf.intercept_ - (clf.coef_ / std) @ mean,
                 temperature=temp, classes=np.array(classes))
        print(name, json.dumps({k: res[k] for k in ("lab_test", "field", "minutes")}))


if __name__ == "__main__":
    main()
