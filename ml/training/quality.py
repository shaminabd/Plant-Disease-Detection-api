import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import ImageFilter

from backend.app.diagnosis.checks import (BLURRY_BELOW, DARK_BELOW, InvalidImage,
                                          brightness_and_sharpness, load_image, quality_problem)
from backend.app.diagnosis.classifier import Classifier, decide

from . import data as D


def main():
    ap = argparse.ArgumentParser(description="Rejection of bad photos by the whole serving path (first version of M4: FR-08 to FR-10, DR-09).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="ml/training/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    data, classifier = Path(a.data), Classifier(Path(a.models_dir))
    meta = classifier.meta
    rng = random.Random(D.SEED)
    split = json.loads((Path(a.results) / "split.json").read_text())
    lab = [data / f for f in rng.sample(split["test"], a.n)]
    objects = rng.sample(D.object_photos(data, "val", unseen=True), a.n)

    def small(img, side=640):
        img.thumbnail((side, side))
        return img

    def blur(img):
        return img.filter(ImageFilter.GaussianBlur(min(img.size) / 50))

    field = rng.sample([f for f, _ in D.wild_split(data)["test"]], a.n)
    plantdoc = rng.sample([f for f, _ in D.field_rows(data)], a.n)
    sets = {"good_lab": (lab, small), "field": (field, small), "plantdoc": (plantdoc, small), "not_a_leaf": (objects, small),
            "blurred_lab": (lab, lambda i: blur(small(i))),
            "dark_lab": (lab, lambda i: small(i).point(lambda v: v // 6))}
    report = {}
    for name, (files, change) in sets.items():
        answers, light, sharp = Counter(), [], []
        for f in files:
            try:
                img = change(load_image(Path(f).read_bytes()))
            except InvalidImage as e:
                answers[f"invalid_{e.code}"] += 1
                continue
            b, s = brightness_and_sharpness(img)
            light.append(b)
            sharp.append(s)
            r = quality_problem(img)
            if r is None:
                d = decide(classifier.probabilities(img), meta["classes"], meta["threshold"])
                r = d["reason"] or "ok"
            answers[r] += 1
        n = len(files)
        report[name] = {"n": n, "rejected": round(1 - answers["ok"] / n, 3),
                        "answers": dict(answers.most_common()),
                        "brightness_p5_p50": [round(float(v), 1) for v in np.percentile(light, [5, 50])],
                        "sharpness_p5_p50_p95": [round(float(v), 1)
                                                 for v in np.percentile(sharp, [5, 50, 95])]}
    out = {"model": classifier.version, "threshold": meta["threshold"], "dark_below": DARK_BELOW,
           "blurry_below": BLURRY_BELOW, "sets": report}
    (Path(a.results) / "quality.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
