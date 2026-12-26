import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import v2

from ml.poc.core import PLANTDOC_MAP, leaf_group, sha1, split_groups
from ml.poc.experiment import EXT, open_rgb

NOT_A_LEAF = "not_a_leaf"
SEED = 42
UNSEEN_OBJECTS = ("n03394916", "n03417042", "n03888257")


def lab_split(data: Path):
    color = data / "pv" / "raw" / "color"
    leaf_map = json.loads((data / "pv" / "leaf-map.json").read_text())
    classes = sorted(d.name for d in color.iterdir() if d.is_dir())
    rows = [(str(f), c, leaf_group(f.name, leaf_map, c))
            for c in classes for f in sorted((color / c).iterdir()) if f.suffix.lower() in EXT]
    return classes, split_groups(rows, seed=SEED)


def field_rows(data: Path):
    rows, seen = [], set()
    for part in ("train", "test"):
        for folder in sorted((data / "plantdoc" / part).iterdir()):
            cls = PLANTDOC_MAP.get(folder.name)
            for f in sorted(folder.iterdir()) if cls else []:
                if f.suffix.lower() not in EXT:
                    continue
                try:
                    open_rgb(f)
                except OSError:
                    continue
                h = sha1(f.read_bytes())
                if h not in seen:
                    seen.add(h)
                    rows.append((str(f), cls))
    return rows


def object_photos(data: Path, part: str, unseen: bool):
    root = data / "imagenette2-320" / part
    return [str(f) for d in sorted(root.iterdir()) if (d.name in UNSEEN_OBJECTS) == unseen
            for f in sorted(d.iterdir())]


def wild_split(data: Path):
    parts = json.loads((data / "wild" / "split.json").read_text())
    return {k: [(str(data / f), c) for f, c in v] for k, v in parts.items()}


def mask_path(color_path: str) -> Path:
    p = Path(color_path.replace("raw/color", "raw/segmented"))
    return p.with_name(p.stem + "_final_masked.jpg")


def on_new_background(path: str, background: str, rng: random.Random):
    mp = mask_path(path)
    if not mp.exists():
        return None
    leaf, cut = open_rgb(path), open_rgb(mp)
    if leaf.size != cut.size:
        return None
    mask = Image.fromarray(((np.asarray(cut).astype(int).sum(2) > 40) * 255).astype(np.uint8))
    share = np.asarray(mask).mean() / 255
    if not 0.05 < share < 0.95:
        return None
    mask = mask.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1))
    side = 320
    canvas = open_rgb(background).resize((side, side))
    size = int(side * rng.uniform(0.7, 1.1))
    angle = rng.uniform(-40, 40)
    leaf = leaf.resize((size, size)).rotate(angle, Image.BILINEAR)
    mask = mask.resize((size, size)).rotate(angle, Image.BILINEAR)
    spot = tuple(rng.randint(min(0, side - size), max(0, side - size)) for _ in range(2))
    canvas.paste(leaf, spot, mask)
    return canvas


def eval_transform(mean, std, size):
    return v2.Compose([v2.Resize((size, size), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
                       v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])


def train_transform(mean, std, size):
    return v2.Compose([
        v2.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.65, 1.5)),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(20),
        v2.ColorJitter(0.35, 0.35, 0.3, 0.04),
        v2.RandomApply([v2.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std),
        v2.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])


class Photos(torch.utils.data.Dataset):
    def __init__(self, rows, tf, backgrounds=(), swap=0.0, fixed=False):
        self.rows, self.tf, self.backgrounds = rows, tf, backgrounds
        self.swap, self.fixed = swap, fixed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        rng = random.Random(SEED + i) if self.fixed else random.Random(torch.randint(2**31, (1,)).item())
        img = None
        if "raw/color" in path and rng.random() < self.swap:
            img = on_new_background(path, rng.choice(self.backgrounds), rng)
        return self.tf(img or open_rgb(path)), label
