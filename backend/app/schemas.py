import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

Language = Literal["kk", "ru", "en"]


class Api(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ErrorOut(Api):
    code: str = Field(examples=["too_small"])
    message: str


class RegisterIn(Api):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    language: Language = "kk"
    consent: bool = Field(False, description="Consent to store the photos and the history (NFR-21)")


class LoginIn(Api):
    email: EmailStr
    password: str = Field(max_length=128)


class TokenOut(Api):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class UserOut(Api):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    email: EmailStr
    language: Language
    consent_at: datetime | None


class UserPatch(Api):
    language: Language | None = None
    consent: Literal[True] | None = None


class Name(Api):
    kk: str
    ru: str
    en: str


class Prediction(Api):
    disease_class: str = Field(examples=["Tomato___Late_blight"])
    crop: Name
    disease: Name
    healthy: bool
    confidence: float = Field(ge=0, le=1)


class DiagnosisOut(Api):
    status: Literal["ok", "retake"]
    id: uuid.UUID
    retake_reason: Literal["dark", "blurry", "not_a_leaf", "low_confidence", "other_crop"] | None = None
    predictions: list[Prediction] = Field(
        description="ok: top 3, best first. low_confidence: three candidates. Otherwise empty. "
                    "Two if the named crop has only two classes.")
    named_crop: Name | None = Field(None, description="The crop that the user named (FR-39)")
    helpful: bool | None = None
    photo_url: str | None = None
    heatmap_url: str | None = None
    model_version: str
    processing_ms: int
    created_at: datetime
    ai_generated: Literal[True] = True


class FeedbackIn(Api):
    helpful: bool | None = Field(description="null removes the mark")


class RecommendIn(Api):
    diagnosis_id: uuid.UUID
    language: Language | None = Field(None, description="Default: the language of the user")


class AdviceItem(Api):
    part: Literal["treatment", "prevention"]
    type: Literal["cultural", "biological", "chemical"]
    text: str
    references: list[int] = Field(min_length=1, description="Numbers from `sources`")


class SourceOut(Api):
    number: int
    passage_id: str
    title: str
    publisher: str
    url: str
    passage: str


class AdviceOut(Api):
    status: Literal["ok", "no_verified_advice"]
    diagnosis_id: uuid.UUID
    language: Language
    mode: Literal["rag", "baseline", "none"]
    items: list[AdviceItem]
    sources: list[SourceOut]
    disclaimer: str
    chemical_warning: str | None = None
    ai_generated: bool


class HistoryEntry(DiagnosisOut):
    advice: AdviceOut | None = None


class Crop(Api):
    id: str = Field(examples=["Tomato"])
    name: Name


class GuideDisease(Api):
    disease_class: str
    crop_id: str
    crop: Name
    disease: Name


class GuideOut(Api):
    crops: list[Crop]
    diseases: list[GuideDisease]


class GuideEntry(GuideDisease):
    language: Language
    signs: list[str] = Field(description="Passages about the symptoms, in the language of the source")
    items: list[AdviceItem]
    sources: list[SourceOut]
    disclaimer: str
    chemical_warning: str | None = None


class HealthOut(Api):
    status: Literal["ok"] = "ok"
    database: bool
    model_version: str | None
    llm_configured: bool
