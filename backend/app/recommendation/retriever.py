import logging

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from ..catalog import CLASSES, crop_of
from ..models import Passage
from .embeddings import embed

log = logging.getLogger("plant")
LIMIT = 6


def find_passages(db: Session, disease_class: str) -> list[Passage]:
    info = CLASSES[disease_class]
    query = select(Passage).options(joinedload(Passage.source)).where(Passage.active)
    if info["healthy"]:
        query = query.where(Passage.crop == crop_of(disease_class), Passage.part == "prevention")
        question = f"how to keep {info['crop']['en']} healthy, prevention"
    else:
        query = query.where(Passage.disease_class == disease_class, Passage.part != "symptoms")
        question = f"treatment and prevention of {info['disease']['en']} on {info['crop']['en']}"
    if db.scalar(query.with_only_columns(Passage.id).limit(1)) is None:
        return []
    try:
        vector = embed([question], "query")[0]
        query = query.order_by(Passage.embedding.cosine_distance(vector), Passage.id)
    except Exception:
        log.exception("embedding model failed, passages are not ranked")
        query = query.order_by(Passage.id)
    return list(db.scalars(query.limit(LIMIT)))
