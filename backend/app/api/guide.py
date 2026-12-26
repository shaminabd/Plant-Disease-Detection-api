from fastapi import APIRouter
from sqlalchemy import select

from ..catalog import CHOICES, CLASSES, crop_of
from ..errors import ApiError
from ..models import Passage
from ..recommendation.service import guide_entry
from ..schemas import ErrorOut, GuideEntry, GuideOut, Language
from ..security import CurrentUser, Db

router = APIRouter(prefix="/guide", tags=["guide"], responses={401: {"model": ErrorOut}})


@router.get("", response_model=GuideOut,
            description="Diseases that have a source, and the crops that can be named before a scan (FR-39).")
def list_diseases(user: CurrentUser, db: Db):
    with_source = set(db.scalars(select(Passage.disease_class).where(Passage.active).distinct()))
    return GuideOut(
        crops=[{"id": c, "name": name} for c, name in CHOICES.items()],
        diseases=[{"disease_class": c, "crop_id": crop_of(c), "crop": i["crop"], "disease": i["disease"]}
                  for c, i in CLASSES.items() if not i["healthy"] and c in with_source])


@router.get("/{disease_class}", response_model=GuideEntry, responses={404: {"model": ErrorOut}})
def open_disease(disease_class: str, user: CurrentUser, db: Db, language: Language | None = None):
    if disease_class not in CLASSES or CLASSES[disease_class]["healthy"]:
        raise ApiError(404, "not_found", "there is no such disease in the guide")
    return guide_entry(db, disease_class, language or user.language)
