"""Shared logic of the proof of concept: image checks, class mapping, split, decision rule."""
import hashlib
import io
import random
from collections import defaultdict

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024      # FR-04 (provisional value)
MIN_SIDE = 224                    # FR-05 (provisional value)
THRESHOLD = 0.60                  # FR-08: placeholder until chosen on a rejection set

# PlantDoc folder name -> PlantVillage class name
PLANTDOC_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


class InvalidImage(ValueError):
    """The upload cannot be classified (the future API answers 422)."""


def load_image(data: bytes) -> Image.Image:
    """Check format, size and resolution (FR-05, NFR-05) and return an RGB image."""
    if not data:
        raise InvalidImage("empty file")
    if len(data) > MAX_BYTES:
        raise InvalidImage("file is larger than 10 MB")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("JPEG", "PNG"):
            raise InvalidImage("only JPEG and PNG are accepted")
        img.load()
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError) as exc:
        raise InvalidImage("broken or unreadable image") from exc
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < MIN_SIDE:
        raise InvalidImage(f"image is smaller than {MIN_SIDE}x{MIN_SIDE}")
    return img


def decide(probs, classes, threshold: float = THRESHOLD) -> dict:
    """Top-3 answer (FR-07); 'retake' when the best confidence is below the threshold (FR-08)."""
    order = sorted(range(len(classes)), key=lambda i: probs[i], reverse=True)[:3]
    top3 = [{"class": classes[i], "confidence": round(float(probs[i]), 4)} for i in order]
    if probs[order[0]] < threshold:
        return {"status": "retake", "candidates": top3}
    return {"status": "ok", "top3": top3}


def leaf_group(filename: str, leaf_map: dict, cls: str) -> str:
    """Identifier of the physical leaf on the photo, from PlantVillage leaf-map.json."""
    stem = filename.rsplit(".", 1)[0]
    key = stem.split("___", 1)[-1].lower().strip()
    for value in leaf_map.get(key, []):
        if value.split(":::")[0] == cls:
            return value
    return f"{cls}:::file:{stem}"   # no record: the photo is its own group


def split_groups(items, seed: int = 42, ratios=(0.70, 0.15, 0.15)) -> dict:
    """Split (path, label, group) rows so that one group is only in one part (DR-03)."""
    by_label = defaultdict(lambda: defaultdict(list))
    for row in items:
        by_label[row[1]][row[2]].append(row)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        groups = sorted(by_label[label])
        rng.shuffle(groups)
        total = sum(len(by_label[label][g]) for g in groups)
        done = 0
        for g in groups:
            share = done / total
            part = "train" if share < ratios[0] else "val" if share < ratios[0] + ratios[1] else "test"
            out[part].extend(by_label[label][g])
            done += len(by_label[label][g])
    return out


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()
