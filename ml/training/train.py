import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from timm.data import Mixup, resolve_data_config
from timm.loss import SoftTargetCrossEntropy

from ml.poc.experiment import nll, scores, softmax, threshold_table
from ml.poc.model import BACKBONES, load_checked, weights_path

from . import data as D

THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.96, 0.05)]
CORRECT = 0.80
FIELD_SHARE = 0.7


def network(name, n_classes, weights_dir=None):
    model = timm.create_model(BACKBONES[name][0], pretrained=False)
    if weights_dir:
        model.load_state_dict(load_checked(weights_path(name, weights_dir)))
    model.reset_classifier(n_classes)
    return model


def predict(model, rows, tf, device, workers, backgrounds=(), swap=0.0):
    loader = torch.utils.data.DataLoader(D.Photos(rows, tf, backgrounds, swap, fixed=True),
                                         batch_size=96, num_workers=workers)
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda"):
        for x, _ in loader:
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def choose_threshold(p, y):
    table = threshold_table(p, y, THRESHOLDS)
    good = [r["threshold"] for r in table if (r["accuracy_of_answered"] or 0) >= CORRECT]
    return min(good, default=THRESHOLDS[-1]), table


def sampling_weights(rows):
    kinds = [(y, "raw/color" in f) for f, y in rows]
    n, per_class = Counter(kinds), Counter(y for _, y in rows)
    out = []
    for y, lab in kinds:
        both = n[y, True] and n[y, False]
        share = (1 - FIELD_SHARE if lab else FIELD_SHARE) if both else 1.0
        out.append(per_class[y] ** 0.5 * share / n[y, lab])
    return out


def macro_f1(logits, y):
    return float(f1_score(y, logits.argmax(1), average="macro", labels=np.unique(y)))


def main():
    ap = argparse.ArgumentParser(description="Fine-tune one ImageNet backbone on laboratory and field photos and measure it (DR-02).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="ml/training/results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--model", default="efficientnet_b0", choices=list(BACKBONES))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--per-epoch", type=int, default=24000, help="photos drawn per epoch")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--size", type=int, default=288)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=D.SEED)
    ap.add_argument("--lab-only", action="store_true", help="comparison: no field photos in training")
    ap.add_argument("--limit", type=int, help="quick check of the code with few photos")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    a = ap.parse_args()
    data, out, models = Path(a.data), Path(a.out), Path(a.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = a.model + ("_lab_only" if a.lab_only else "") + (f"_s{a.seed}" if a.seed != D.SEED else "")
    start = time.time()

    lab_classes, lab = D.lab_split(data)
    wild = D.wild_split(data)
    (out / "split.json").write_text(json.dumps(
        {k: [str(Path(r[0]).relative_to(data)) for r in v] for k, v in lab.items()}))
    classes = sorted(set(lab_classes) | {c for v in wild.values() for _, c in v})
    index, n = {c: i for i, c in enumerate(classes)}, len(classes)
    lab = {k: [(r[0], index[r[1]]) for r in v] for k, v in lab.items()}
    wild = {k: [(f, index[c]) for f, c in v] for k, v in wild.items()}
    objects = D.object_photos(data, "train", unseen=False)
    objects = [objects[i] for i in np.random.default_rng(D.SEED).permutation(len(objects))]
    n_obj = 1200
    extra = [(f, n) for f in objects[:n_obj]]
    val_bg, train_bg = objects[n_obj:n_obj + 500], objects[n_obj + 500:]
    if a.limit:
        lab, wild = ({k: v[:: max(1, len(v) // a.limit)] for k, v in s.items()} for s in (lab, wild))

    model = network(a.model, n + 1, data / "weights").to(device, memory_format=torch.channels_last)
    cfg = resolve_data_config({}, model=model)
    eval_tf = D.eval_transform(cfg["mean"], cfg["std"], a.size)
    train_tf = D.train_transform(cfg["mean"], cfg["std"], a.size)
    rows = lab["train"] + ([] if a.lab_only else wild["train"]) + extra
    sampler = torch.utils.data.WeightedRandomSampler(sampling_weights(rows), a.per_epoch)
    loader = torch.utils.data.DataLoader(
        D.Photos(rows, train_tf, train_bg, 0.6), batch_size=a.batch, sampler=sampler,
        num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0, pin_memory=True)
    mix = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5, label_smoothing=0.1, num_classes=n + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(loader),
                                                pct_start=0.15)
    loss_fn = SoftTargetCrossEntropy()
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="plant-disease-ai", name=tag, config=vars(a),
                         mode=os.environ.get("WANDB_MODE", "offline"))
    print(tag, "classes", n, "lab", len(lab["train"]), "field", len(wild["train"]), flush=True)

    y_lab, y_wild = (np.array([r[1] for r in s["val"]]) for s in (lab, wild))
    best, history = None, []
    for epoch in range(a.epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = mix(x.to(device, non_blocking=True, memory_format=torch.channels_last), y.to(device))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        z_lab = predict(model, lab["val"], eval_tf, device, a.workers, val_bg, 0.5)
        z_wild = predict(model, wild["val"], eval_tf, device, a.workers)
        f1 = [macro_f1(z_lab, y_lab), macro_f1(z_wild, y_wild)]
        row = {"epoch": epoch + 1, "loss": round(total / len(loader), 4), "val_f1_lab": round(f1[0], 4),
               "val_f1_field": round(f1[1], 4), "minutes": round((time.time() - start) / 60, 1)}
        history.append(row)
        print(tag, row, flush=True)
        if run:
            run.log(row)
        if best is None or np.mean(f1) > best[0]:
            best = (float(np.mean(f1)), epoch + 1, z_wild,
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    score, epoch, z_wild, state = best
    torch.save(state, models / f"{tag}.pt")
    model.load_state_dict(state)
    temp = float(min(np.linspace(0.3, 4, 75), key=lambda t: nll(softmax(z_wild, t), y_wild)))
    threshold, val_table = choose_threshold(softmax(z_wild, temp)[:, :n], y_wild)

    def answered(p):
        return (p.argmax(1) != n) & (p[:, :n].max(1) >= threshold)

    def report(rows):
        y = np.array([r[1] for r in rows])
        p = softmax(predict(model, rows, eval_tf, device, a.workers), temp)
        ok = answered(p)
        return scores(p, y) | {
            "answered_at_threshold": float(ok.mean()),
            "accuracy_of_answered": float((p.argmax(1) == y)[ok].mean()) if ok.any() else None,
            "thresholds": threshold_table(p, y, THRESHOLDS),
            "recall_per_class": {classes[c]: round(float(r), 3) for c, r in zip(
                np.unique(y), recall_score(y, p.argmax(1), labels=np.unique(y), average=None,
                                           zero_division=0))},
            "confusion": confusion_matrix(y, p.argmax(1), labels=range(n + 1)).tolist()}

    unseen = [(f, n) for f in D.object_photos(data, "val", unseen=True)]
    p_obj = softmax(predict(model, unseen, eval_tf, device, a.workers), temp)
    result = {
        "model": a.model, "lab_only": a.lab_only, "size": a.size, "epochs": a.epochs,
        "best_epoch": epoch, "seed": a.seed, "val_score": score, "temperature": temp,
        "threshold": threshold,
        "threshold_rule": f"lowest T with >= {CORRECT:.0%} correct answers on field validation photos",
        "classes": classes, "train_photos": {"lab": len(lab["train"]),
                                             "field": 0 if a.lab_only else len(wild["train"]),
                                             "not_a_leaf": len(extra)},
        "threshold_validation": val_table, "history": history,
        "lab_test": report(lab["test"]), "field_test": report(wild["test"]),
        "plantdoc": report([(f, index[c]) for f, c in D.field_rows(data)]),
        "not_a_leaf": {"n": len(unseen), "kinds": "French horn, garbage truck, parachute "
                       "(kinds of objects not used in training)",
                       "rejected": float(1 - answered(p_obj).mean())},
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__, "timm": timm.__version__,
        "minutes": round((time.time() - start) / 60, 1)}
    (out / f"{tag}.json").write_text(json.dumps(result, indent=1))
    (models / f"{tag}.train.json").write_text(json.dumps(
        {"backbone": a.model, "classes": classes, "temperature": temp, "threshold": threshold,
         "size": a.size, "val_score": score}))
    brief = {k: round(result[k]["accuracy"], 4) for k in ("lab_test", "field_test", "plantdoc")}
    print("RESULT", tag, brief, "T", threshold, "answered", round(result["field_test"]["answered_at_threshold"], 3),
          "correct", round(result["field_test"]["accuracy_of_answered"] or 0, 3), "rejected", result["not_a_leaf"]["rejected"])
    if run:
        run.summary.update(brief)
        run.finish()


if __name__ == "__main__":
    main()
