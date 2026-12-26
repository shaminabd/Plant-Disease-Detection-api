from datetime import datetime, timezone

from fastapi import APIRouter
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ..errors import ApiError
from ..models import Diagnosis, User
from ..schemas import ErrorOut, LoginIn, RegisterIn, TokenOut, UserOut, UserPatch
from ..security import DUMMY_HASH, Config, CurrentUser, Db, create_token, hasher, password_matches
from ..storage import Storage

router = APIRouter(prefix="/auth", tags=["accounts"])


@router.post("/register", status_code=201, response_model=UserOut,
             responses={409: {"model": ErrorOut}, 422: {"model": ErrorOut}})
def register(body: RegisterIn, db: Db):
    user = User(email=body.email.lower(), password_hash=hasher.hash(body.password),
                language=body.language,
                consent_at=datetime.now(timezone.utc) if body.consent else None)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ApiError(409, "email_taken", "this email is already registered") from None
    return user


@router.post("/login", response_model=TokenOut, responses={401: {"model": ErrorOut}})
def login(body: LoginIn, db: Db, settings: Config):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not password_matches(body.password, user.password_hash if user else DUMMY_HASH) or not user:
        raise ApiError(401, "wrong_credentials", "wrong email or password")
    return TokenOut(access_token=create_token(user.id, settings))


@router.get("/me", response_model=UserOut, responses={401: {"model": ErrorOut}})
def me(user: CurrentUser):
    return user


@router.patch("/me", response_model=UserOut, responses={401: {"model": ErrorOut}})
def change(body: UserPatch, user: CurrentUser, db: Db):
    if body.language:
        user.language = body.language
    if body.consent and user.consent_at is None:
        user.consent_at = datetime.now(timezone.utc)
    db.commit()
    return user


@router.delete("/me", status_code=204, responses={401: {"model": ErrorOut}},
               description="Removes the account, the history and all photos. Photos go first: if the storage is\ndown, the account stays and the user can try again.")
def delete_account(user: CurrentUser, db: Db, storage: Storage):
    for photo, heatmap in db.execute(select(Diagnosis.photo_key, Diagnosis.heatmap_key)
                                     .where(Diagnosis.user_id == user.id)).all():
        storage.delete(photo, heatmap)
    db.delete(user)
    db.commit()
