import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from timm.data import resolve_data_config

from backend.app.diagnosis.classifier import decide

from ml.poc.experiment import softmax

from . import data as D
from .train import network, predict

SHARES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
MAX_REFUSED = 0.05


def crop(name):
    return name.split("___")[0]


def main():
    ap = argparse.ArgumentParser(description="What changes when the user names the crop before the scan (FR-39, ADR-007).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="ml/training/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    data, models = Path(a.data), Path(a.models_dir)
    meta = json.loads((models / f"{a.model}.train.json").read_text())
    classes, threshold = meta["classes"], meta["threshold"]
    index = {c: i for i, c in enumerate(classes)}
    crops = sorted({crop(c) for c in classes})
    choices = [k for k in crops if sum(crop(c) == k for c in classes) > 1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = network(a.model, len(classes) + 1).to(device)
    model.load_state_dict(torch.load(models / f"{a.model}.pt", weights_only=True))
    cfg = resolve_data_config({}, model=model)
    tf = D.eval_transform(cfg["mean"], cfg["std"], meta["size"])

    def run(rows):
        rows = [(f, index[c]) for f, c in rows if crop(c) in choices]
        p = softmax(predict(model, rows, tf, device, a.workers), meta["temperature"])
        return p, [classes[y] for _, y in rows]

    wild = D.wild_split(data)
    p, y = run(wild["val"])
    share = [q[: len(classes)][[crop(c) == crop(t) for c in classes]].sum() for q, t in zip(p, y)]
    table = [{"share": m, "refused": round(float(np.mean(np.array(share) < m)), 4)} for m in SHARES]
    least = max(r["share"] for r in table if r["refused"] <= MAX_REFUSED)

    def score(p, y, named):
        out = [decide(q, classes, threshold, n, least) for q, n in zip(p, named)]
        ok = [o["status"] == "ok" for o in out]
        right = [k and o["top3"][0]["class"] == t for k, o, t in zip(ok, out, y)]
        return {"answered": round(float(np.mean(ok)), 4),
                "correct_among_answered": round(sum(right) / max(1, sum(ok)), 4),
                "correct_answers_of_all": round(float(np.mean(right)), 4)}

    rng, sets = random.Random(D.SEED), {}
    for name, rows in (("field_test", wild["test"]), ("plantdoc", D.field_rows(data))):
        p, y = run(rows)
        own = [crop(t) for t in y]
        wrong = [rng.choice([k for k in choices if k != c]) for c in own]

        def best(q, c):
            return max((i for i, k in enumerate(classes) if c is None or crop(k) == c), key=lambda i: q[i])
        sets[name] = {
            "n": len(y),
            "first_answer_right": {
                "crop_not_named": round(float(np.mean([classes[best(q, None)] == t for q, t in zip(p, y)])), 4),
                "crop_named": round(float(np.mean([classes[best(q, c)] == t for q, c, t in zip(p, own, y)])), 4)},
            "with_rejection": {"crop_not_named": score(p, y, [None] * len(y)),
                               "crop_named": score(p, y, own),
                               "wrong_crop_named": score(p, y, wrong)}}
    out = {"model": a.model, "threshold": threshold, "least_share": least, "validation": table,
           "crops_to_choose": len(choices), "sets": sets}
    (Path(a.results) / "crop_choice.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
