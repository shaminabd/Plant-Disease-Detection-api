from fastapi import APIRouter

from ..errors import ApiError
from ..recommendation.service import advice_out, recommend
from ..schemas import AdviceOut, ErrorOut, RecommendIn
from ..security import Config, CurrentUser, Db
from .history import own_diagnosis

router = APIRouter(tags=["recommendations"])


@router.post("/recommend", response_model=AdviceOut,
             responses={c: {"model": ErrorOut} for c in (401, 404, 409, 422)})
def recommend_for_diagnosis(body: RecommendIn, user: CurrentUser, db: Db, settings: Config):
    diagnosis = own_diagnosis(db, user, body.diagnosis_id)
    if diagnosis.status != "ok":
        raise ApiError(409, "diagnosis_not_accepted", "take a new photo first")
    return advice_out(recommend(db, diagnosis, body.language or user.language, settings))
