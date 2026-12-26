import json
from pathlib import Path

CLASSES: dict[str, dict] = json.loads(
    (Path(__file__).parent / "classes.json").read_text(encoding="utf-8"))


def crop_of(disease_class: str) -> str:
    return disease_class.split("___")[0]


CHOICES: dict[str, dict] = {
    crop_of(c): info["crop"] for c, info in CLASSES.items()
    if sum(crop_of(other) == crop_of(c) for other in CLASSES) > 1}


def describe(prediction: dict) -> dict:
    return {"disease_class": prediction["class"], "confidence": prediction["confidence"],
            **CLASSES[prediction["class"]]}
