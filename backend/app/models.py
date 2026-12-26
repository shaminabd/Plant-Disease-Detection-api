import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def pk():
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def now():
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = pk()
    email: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(2), default="kk")
    consent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = now()


class Diagnosis(Base):
    __tablename__ = "diagnoses"
    id: Mapped[uuid.UUID] = pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(8))
    retake_reason: Mapped[str | None] = mapped_column(String(20))
    photo_key: Mapped[str | None] = mapped_column(Text)
    heatmap_key: Mapped[str | None] = mapped_column(Text)
    top3: Mapped[list] = mapped_column(JSONB)
    model_version: Mapped[str] = mapped_column(Text)
    processing_ms: Mapped[int] = mapped_column(Integer)
    named_crop: Mapped[str | None] = mapped_column(String(40))
    helpful: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = now()
    advice: Mapped[list["Advice"]] = relationship(back_populates="diagnosis",
                                                  order_by="Advice.created_at",
                                                  passive_deletes=True)


class Source(Base):
    __tablename__ = "sources"
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    publisher: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    type: Mapped[str] = mapped_column(String(40))
    language: Mapped[str] = mapped_column(String(2))
    licence_note: Mapped[str] = mapped_column(Text)


class Passage(Base):
    __tablename__ = "passages"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id"))
    disease_class: Mapped[str] = mapped_column(String(80), index=True)
    crop: Mapped[str] = mapped_column(String(40), index=True)
    part: Mapped[str] = mapped_column(String(12))
    text: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    embedding_model: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector())
    source: Mapped[Source] = relationship()


class BaselineAdvice(Base):
    __tablename__ = "baseline_advice"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    disease_class: Mapped[str] = mapped_column(String(80), index=True)
    language: Mapped[str] = mapped_column(String(2))
    part: Mapped[str] = mapped_column(String(12))
    type: Mapped[str] = mapped_column(String(12))
    item_no: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    passage_id: Mapped[str] = mapped_column(ForeignKey("passages.id"))


class Advice(Base):
    __tablename__ = "advice"
    id: Mapped[uuid.UUID] = pk()
    diagnosis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("diagnoses.id", ondelete="CASCADE"),
                                                    index=True)
    language: Mapped[str] = mapped_column(String(2))
    mode: Mapped[str] = mapped_column(String(8))
    llm_model: Mapped[str | None] = mapped_column(Text)
    items: Mapped[list] = mapped_column(JSONB)
    created_at: Mapped[datetime] = now()
    diagnosis: Mapped[Diagnosis] = relationship(back_populates="advice")
    references: Mapped[list["AdviceReference"]] = relationship(cascade="all, delete-orphan",
                                                               passive_deletes=True)


class AdviceReference(Base):
    __tablename__ = "advice_references"
    advice_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("advice.id", ondelete="CASCADE"),
                                                 primary_key=True)
    item_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    passage_id: Mapped[str] = mapped_column(ForeignKey("passages.id"), primary_key=True)
    passage: Mapped[Passage] = relationship()
