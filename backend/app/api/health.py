from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ..diagnosis.service import get_diagnosis_service
from ..errors import ApiError
from ..schemas import HealthOut
from ..security import Config, Db

router = APIRouter(tags=["service"])


@router.get("/health", response_model=HealthOut,
            description="200 while the service runs (FR-32); the fields show which parts are ready.")
def health(db: Db, settings: Config):
    try:
        db.execute(text("SELECT 1"))
        database = True
    except SQLAlchemyError:
        database = False
    try:
        version = get_diagnosis_service().version
    except ApiError:
        version = None
    return HealthOut(database=database, model_version=version, llm_configured=settings.llm_enabled)
