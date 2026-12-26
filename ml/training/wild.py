import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

from ml.poc.model import build

from . import data as D

SHORT_SIDE = 384
MIN_SIDE = 160
MIN_PHOTOS = 60
SAME_PHOTO = 0.85

T, G, C = "Tomato", "Grape", "Corn_(maize)"
CLASSES = {
    "Apple___Apple_scab": ["apple scab"], "Apple___Black_rot": ["apple black rot"],
    "Apple___Cedar_apple_rust": ["apple rust"], "Apple___healthy": ["apple leaf"],
    "Apple___Mosaic_virus": ["apple mosaic virus"],
    "Bean___Halo_blight": ["bean halo blight"], "Bean___Mosaic_virus": ["bean mosaic virus"],
    "Bean___Rust": ["bean rust"], "Bean___healthy": ["bean leaf"],
    "Blueberry___healthy": ["blueberry leaf"], "Blueberry___Rust": ["blueberry rust"],
    "Cabbage___Alternaria_leaf_spot": ["cabbage alternaria leaf spot"],
    "Cabbage___Black_rot": ["cabbage black rot"], "Cabbage___healthy": ["cabbage leaf"],
    "Cherry_(including_sour)___Leaf_spot": ["cherry leaf spot"],
    "Cherry_(including_sour)___Powdery_mildew": ["cherry powdery mildew"],
    "Cherry_(including_sour)___healthy": ["cherry leaf"],
    f"{C}___Cercospora_leaf_spot Gray_leaf_spot": ["corn gray leaf spot"],
    f"{C}___Common_rust_": ["corn rust"], f"{C}___Northern_Leaf_Blight": ["corn northern leaf blight"],
    f"{C}___Smut": ["corn smut"], f"{C}___healthy": ["corn leaf"],
    "Cucumber___Angular_leaf_spot": ["cucumber angular leaf spot"],
    "Cucumber___Bacterial_wilt": ["cucumber bacterial wilt"],
    "Cucumber___Powdery_mildew": ["cucumber powdery mildew"], "Cucumber___healthy": ["cucumber leaf"],
    "Eggplant___Cercospora_leaf_spot": ["eggplant cercospora leaf spot"],
    "Eggplant___healthy": ["eggplant leaf"],
    "Garlic___Leaf_blight": ["garlic leaf blight"], "Garlic___Rust": ["garlic rust"],
    "Garlic___healthy": ["garlic leaf"],
    f"{G}___Black_rot": ["grape black rot"], f"{G}___Downy_mildew": ["grape downy mildew"],
    f"{G}___Leaf_blight_(Isariopsis_Leaf_Spot)": ["grape leaf spot"],
    f"{G}___Leafroll": ["grapevine leafroll disease"], f"{G}___healthy": ["grape leaf"],
    "Lettuce___Downy_mildew": ["lettuce downy mildew"], "Lettuce___Mosaic_virus": ["lettuce mosaic virus"],
    "Lettuce___healthy": ["lettuce leaf"],
    "Orange___Haunglongbing_(Citrus_greening)": ["citrus greening disease"],
    "Orange___Canker": ["citrus canker"],
    "Peach___Brown_rot": ["peach brown rot"], "Peach___Leaf_curl": ["peach leaf curl"],
    "Peach___healthy": ["peach leaf"],
    "Pepper,_bell___Bacterial_spot": ["bell pepper leaf spot", "bell pepper bacterial spot"],
    "Pepper,_bell___Blossom_end_rot": ["bell pepper blossom end rot"],
    "Pepper,_bell___healthy": ["bell pepper leaf"],
    "Plum___Pocket_disease": ["plum pocket disease"], "Plum___healthy": ["plum leaf"],
    "Potato___Early_blight": ["potato early blight"], "Potato___Late_blight": ["potato late blight"],
    "Potato___healthy": ["potato leaf"],
    "Raspberry___healthy": ["raspberry leaf"],
    "Rice___Blast": ["rice blast"], "Rice___Sheath_blight": ["rice sheath blight"],
    "Rice___healthy": ["rice leaf"],
    "Soybean___Frogeye_leaf_spot": ["soybean frog eye leaf spot"], "Soybean___healthy": ["soybean leaf"],
    "Squash___Powdery_mildew": ["squash powdery mildew", "zucchini powdery mildew"],
    "Squash___Yellow_mosaic_virus": ["zucchini yellow mosaic virus"], "Squash___healthy": ["squash leaf"],
    "Strawberry___Anthracnose": ["strawberry anthracnose"],
    "Strawberry___Leaf_scorch": ["strawberry leaf scorch"], "Strawberry___healthy": ["strawberry leaf"],
    f"{T}___Bacterial_spot": ["tomato bacterial leaf spot"], f"{T}___Early_blight": ["tomato early blight"],
    f"{T}___Late_blight": ["tomato late blight"], f"{T}___Leaf_Mold": ["tomato leaf mold"],
    f"{T}___Septoria_leaf_spot": ["tomato septoria leaf spot"],
    f"{T}___Tomato_Yellow_Leaf_Curl_Virus": ["tomato yellow leaf curl virus"],
    f"{T}___Tomato_mosaic_virus": ["tomato mosaic virus"], f"{T}___healthy": ["tomato leaf"],
    "Wheat___Bacterial_leaf_streak": ["wheat bacterial leaf streak (black chaff)"],
    "Wheat___Head_scab": ["wheat head scab"], "Wheat___Leaf_rust": ["wheat leaf rust"],
    "Wheat___Loose_smut": ["wheat loose smut"], "Wheat___Powdery_mildew": ["wheat powdery mildew"],
    "Wheat___Septoria_blotch": ["wheat septoria blotch"], "Wheat___Stem_rust": ["wheat stem rust"],
    "Wheat___Stripe_rust": ["wheat stripe rust"],
}
NAME_TO_CLASS = {name: cls for cls, names in CLASSES.items() for name in names}


def members(zips: Path):
    rows = []
    with zipfile.ZipFile(zips / "plantwild.zip") as z:
        for n in sorted(z.namelist()):
            cls = NAME_TO_CLASS.get(n.split("/")[2]) if n.count("/") == 3 else None
            if cls and not n.endswith("/"):
                rows.append(("plantwild", n, cls))
    with zipfile.ZipFile(zips / "plantseg.zip") as z:
        table = csv.DictReader(io.StringIO(z.read("plantseg/Metadata.csv").decode("utf-8-sig")))
        cls_of = {r["Name"]: NAME_TO_CLASS.get(r["Disease"]) for r in table}
        for n in sorted(z.namelist()):
            cls = cls_of.get(n.rsplit("/", 1)[-1])
            if cls and "/images/" in n:
                rows.append(("plantseg", n, cls))
    return rows


def save_part(job):
    zips, out, rows = job
    opened = {n: zipfile.ZipFile(zips / f"{n}.zip") for n in ("plantwild", "plantseg")}
    done = []
    for archive, name, cls in rows:
        try:
            raw = opened[archive].read(name)
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        except (OSError, SyntaxError, ValueError, zipfile.BadZipFile, Image.DecompressionBombError):
            continue
        if min(img.size) < MIN_SIDE:
            continue
        scale = SHORT_SIDE / min(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        path = out / cls / f"{archive}_{hashlib.sha1(raw).hexdigest()[:16]}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, "JPEG", quality=90)
        done.append((str(path), cls))
    return done


def extract(zips: Path, out: Path, workers: int):
    wanted = members(zips)
    with ProcessPoolExecutor(workers) as pool:
        parts = pool.map(save_part, [(zips, out, wanted[i::workers * 4]) for i in range(workers * 4)])
        rows = sorted({r for p in parts for r in p})
    print("photos in the archives:", len(wanted), "saved:", len(rows), flush=True)
    return rows


def similar_groups(features: np.ndarray, threshold: float, device: str) -> np.ndarray:
    parent = list(range(len(features)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    x = torch.from_numpy(features).to(device)
    for start in range(0, len(x), 1024):
        near = (x[start:start + 1024] @ x.T > threshold).nonzero().cpu().numpy()
        for i, j in near:
            a, b = root(i + start), root(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([root(i) for i in range(len(parent))])


def split(rows, groups, plantdoc_groups, seed=D.SEED):
    by_group = defaultdict(list)
    for row, g in zip(rows, groups):
        by_group[g].append(row)
    stats, by_class = Counter(), defaultdict(list)
    for g, items in sorted(by_group.items()):
        if g in plantdoc_groups:
            stats["also_in_plantdoc"] += len(items)
        elif len({c for _, c in items}) > 1:
            stats["two_labels"] += len(items)
        else:
            by_class[items[0][1]].append(items)
    out, rng = {"train": [], "val": [], "test": []}, random.Random(seed)
    for cls in sorted(by_class):
        found = by_class[cls]
        if len(found) < MIN_PHOTOS:
            stats[f"too_few:{cls}"] = len(found)
            continue
        rng.shuffle(found)
        n = round(0.15 * len(found))
        out["test"] += [g[0] for g in found[:n]]
        out["val"] += [g[0] for g in found[n:2 * n]]
        out["train"] += [row for g in found[2 * n:] for row in g]
    return out, stats


def main():
    ap = argparse.ArgumentParser(description="Field photos for training: PlantWild and PlantSeg (leaves, fruits, ears; real backgrounds).")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--zips", type=Path, default=Path("data/zips"))
    ap.add_argument("--reuse", action="store_true", help="photos are already saved: only split again")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out, device = a.data / "wild", "cuda" if torch.cuda.is_available() else "cpu"
    if a.reuse:
        rows = sorted((str(p), p.parent.name) for p in out.glob("*/*.jpg"))
        print("photos:", len(rows))
    else:
        rows = extract(a.zips, out, a.workers)

    plantdoc = D.field_rows(a.data)
    model, _ = build("efficientnet_b0", a.data / "weights")
    model.to(device)
    tf = v2.Compose([v2.Resize((224, 224), antialias=True), v2.ToImage(),
                     v2.ToDtype(torch.float32, scale=True), v2.Normalize([.485, .456, .406], [.229, .224, .225])])
    loader = torch.utils.data.DataLoader(D.Photos([(f, 0) for f, _ in rows + plantdoc], tf),
                                         batch_size=128, num_workers=a.workers)
    with torch.inference_mode():
        x = torch.cat([torch.nn.functional.normalize(model(b.to(device)), dim=1).cpu() for b, _ in loader])
    np.save(out / "features.npy", x.numpy().astype(np.float16))
    groups = similar_groups(x.numpy(), SAME_PHOTO, device)
    parts, stats = split(rows, groups[:len(rows)], set(groups[len(rows):]))
    (out / "split.json").write_text(json.dumps(
        {k: [(str(Path(f).relative_to(a.data)), c) for f, c in v] for k, v in parts.items()}, indent=0))
    print("split:", {k: len(v) for k, v in parts.items()}, "removed:", dict(stats))
    print("classes:", len({c for v in parts.values() for _, c in v}))


if __name__ == "__main__":
    main()
