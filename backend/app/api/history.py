import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Response
from sqlalchemy import select

from ..errors import ApiError
from ..models import Diagnosis, User
from ..recommendation.service import advice_out
from ..schemas import DiagnosisOut, ErrorOut, FeedbackIn, HistoryEntry
from ..security import CurrentUser, Db
from ..storage import Storage
from .diagnose import diagnosis_fields

router = APIRouter(prefix="/history", tags=["history"],
                   responses={401: {"model": ErrorOut}, 404: {"model": ErrorOut}})


def own_diagnosis(db, user: User, diagnosis_id: uuid.UUID) -> Diagnosis:
    d = db.scalar(select(Diagnosis).where(Diagnosis.id == diagnosis_id,
                                          Diagnosis.user_id == user.id))
    if d is None:
        raise ApiError(404, "not_found", "there is no such diagnosis in your history")
    return d


@router.get("", response_model=list[DiagnosisOut],
            description="Accepted diagnoses, newest first. Retake attempts are kept only for statistics (D-4).")
def list_history(user: CurrentUser, db: Db, limit: Annotated[int, Query(ge=1, le=100)] = 50,
                 offset: Annotated[int, Query(ge=0)] = 0):
    rows = db.scalars(select(Diagnosis)
                      .where(Diagnosis.user_id == user.id, Diagnosis.status == "ok")
                      .order_by(Diagnosis.created_at.desc()).limit(limit).offset(offset))
    return [diagnosis_fields(d) for d in rows]


@router.get("/{diagnosis_id}", response_model=HistoryEntry)
def open_entry(diagnosis_id: uuid.UUID, user: CurrentUser, db: Db):
    d = own_diagnosis(db, user, diagnosis_id)
    in_language = [a for a in d.advice if a.language == user.language]
    last = (in_language or d.advice or [None])[-1]
    return HistoryEntry(**diagnosis_fields(d), advice=advice_out(last) if last else None)


@router.patch("/{diagnosis_id}", response_model=DiagnosisOut,
              description="Was the result helpful (FR-27). It is only stored: the model does not learn from it (W-07).")
def give_feedback(diagnosis_id: uuid.UUID, body: FeedbackIn, user: CurrentUser, db: Db):
    d = own_diagnosis(db, user, diagnosis_id)
    d.helpful = body.helpful
    db.commit()
    return diagnosis_fields(d)


def image(db, user, storage, diagnosis_id, column: str, media_type: str) -> Response:
    key = getattr(own_diagnosis(db, user, diagnosis_id), column)
    if key is None:
        raise ApiError(404, "not_found", "no photo is stored for this entry")
    return Response(storage.get(key), media_type=media_type,
                    headers={"Cache-Control": "private, no-store"})


@router.get("/{diagnosis_id}/photo", response_class=Response,
            responses={200: {"content": {"image/jpeg": {}}}})
def photo(diagnosis_id: uuid.UUID, user: CurrentUser, db: Db, storage: Storage):
    return image(db, user, storage, diagnosis_id, "photo_key", "image/jpeg")


@router.get("/{diagnosis_id}/heatmap", response_class=Response,
            responses={200: {"content": {"image/png": {}}}})
def heatmap(diagnosis_id: uuid.UUID, user: CurrentUser, db: Db, storage: Storage):
    return image(db, user, storage, diagnosis_id, "heatmap_key", "image/png")


@router.delete("/{diagnosis_id}", status_code=204)
def delete_entry(diagnosis_id: uuid.UUID, user: CurrentUser, db: Db, storage: Storage):
    d = own_diagnosis(db, user, diagnosis_id)
    storage.delete(d.photo_key, d.heatmap_key)
    db.delete(d)
    db.commit()
