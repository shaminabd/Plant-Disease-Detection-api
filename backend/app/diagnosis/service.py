import io
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from PIL import Image

from ..config import get_settings
from ..errors import ApiError
from .checks import load_image, quality_problem
from .classifier import Classifier, decide
from .gradcam import Explainer

log = logging.getLogger("plant")
STORED_SIDE = 1600


@dataclass
class Outcome:
    status: str
    reason: str | None
    top3: list[dict]
    processing_ms: int = 0
    photo: bytes | None = None
    heatmap: bytes | None = None
    probabilities: list[float] = field(default_factory=list)


class DiagnosisService:
    def __init__(self, classifier: Classifier, explainer: Explainer):
        self.classifier, self.explainer = classifier, explainer

    @property
    def version(self) -> str:
        return self.classifier.version

    def run(self, data: bytes, crop: str | None = None) -> Outcome:
        start = time.perf_counter()
        img = load_image(data)
        img.thumbnail((STORED_SIDE, STORED_SIDE))
        problem = quality_problem(img)
        if problem:
            out = Outcome("retake", problem, [])
        else:
            meta = self.classifier.meta
            probs = self.classifier.probabilities(img)
            out = Outcome(**decide(probs, meta["classes"], meta["threshold"], crop),
                          probabilities=[round(float(p), 4) for p in probs])
            if out.status == "ok":
                best = meta["classes"].index(out.top3[0]["class"])
                out.heatmap = self.explainer.heatmap_png(img, best)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=90)
                out.photo = buf.getvalue()
        out.processing_ms = round((time.perf_counter() - start) * 1000)
        return out


@lru_cache
def load_service() -> DiagnosisService:
    folder = get_settings().model_dir
    classifier = Classifier(folder)
    return DiagnosisService(classifier, Explainer(folder, classifier.meta))


def get_diagnosis_service() -> DiagnosisService:
    try:
        return load_service()
    except FileNotFoundError:
        log.error("no model files in %s, see ml/README.md", get_settings().model_dir)
    except Exception:
        log.exception("the model cannot be loaded")
    raise ApiError(503, "model_unavailable", "the diagnosis model is not installed on the server")


Diagnoser = Annotated[DiagnosisService, Depends(get_diagnosis_service)]
