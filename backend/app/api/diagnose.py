import json
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from ..catalog import CHOICES, describe
from ..diagnosis.checks import MAX_BYTES, InvalidImage
from ..diagnosis.service import Diagnoser
from ..errors import ApiError
from ..models import Diagnosis
from ..schemas import DiagnosisOut, ErrorOut
from ..security import CurrentUser, Db
from ..storage import Storage

router = APIRouter(tags=["diagnosis"])
log = logging.getLogger("plant")


def diagnosis_fields(d: Diagnosis) -> dict:
    base = f"/api/v1/history/{d.id}"
    return dict(id=d.id, status=d.status, retake_reason=d.retake_reason,
                predictions=[describe(p) for p in d.top3], model_version=d.model_version,
                processing_ms=d.processing_ms, created_at=d.created_at,
                named_crop=CHOICES.get(d.named_crop), helpful=d.helpful,
                photo_url=f"{base}/photo" if d.photo_key else None,
                heatmap_url=f"{base}/heatmap" if d.heatmap_key else None)


@router.post("/diagnose", response_model=DiagnosisOut,
             responses={c: {"model": ErrorOut} for c in (401, 403, 422, 503)})
def diagnose(photo: Annotated[UploadFile, File(description="JPEG or PNG, up to 10 MB")],
             user: CurrentUser, db: Db, storage: Storage, service: Diagnoser,
             crop: Annotated[str | None, Form(description="Optional: a crop id from GET /guide")] = None):
    if user.consent_at is None:
        raise ApiError(403, "consent_required", "consent to store photos is needed before a scan")
    if crop and crop not in CHOICES:
        raise ApiError(422, "invalid_crop", "this crop is not in the list")
    try:
        result = service.run(photo.file.read(MAX_BYTES + 1), crop or None)
    except InvalidImage as e:
        raise ApiError(422, e.code, str(e)) from e

    d = Diagnosis(id=uuid.uuid4(), user_id=user.id, status=result.status,
                  retake_reason=result.reason, top3=result.top3, model_version=service.version,
                  processing_ms=result.processing_ms, named_crop=crop or None)
    if result.status == "ok":
        d.photo_key, d.heatmap_key = f"{user.id}/{d.id}.jpg", f"{user.id}/{d.id}.png"
        storage.put(d.photo_key, result.photo, "image/jpeg")
        storage.put(d.heatmap_key, result.heatmap, "image/png")
    db.add(d)
    try:
        db.commit()
    except Exception:
        storage.delete(d.photo_key, d.heatmap_key)
        raise
    log.info("diagnosis %s", json.dumps({
        "id": str(d.id), "user_id": str(user.id), "status": d.status, "reason": d.retake_reason, "crop": d.named_crop,
        "ms": d.processing_ms, "model": d.model_version, "probabilities": result.probabilities}))
    return diagnosis_fields(d)
