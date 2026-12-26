import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def created():
    return sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                     nullable=False)


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "users",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(254), nullable=False, unique=True),
        sa.Column("password_hash", sa.Text, nullable=False),
        sa.Column("language", sa.String(2), nullable=False),
        sa.Column("consent_at", sa.DateTime(timezone=True)),
        created())
    op.create_table(
        "diagnoses",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False, index=True),
        sa.Column("status", sa.String(8), nullable=False),
        sa.Column("retake_reason", sa.String(20)),
        sa.Column("photo_key", sa.Text),
        sa.Column("heatmap_key", sa.Text),
        sa.Column("top3", JSONB, nullable=False),
        sa.Column("model_version", sa.Text, nullable=False),
        sa.Column("processing_ms", sa.Integer, nullable=False),
        created())
    op.create_table(
        "sources",
        sa.Column("id", sa.String(80), primary_key=True),
        *(sa.Column(c, sa.Text, nullable=False) for c in ("title", "publisher", "url")),
        sa.Column("type", sa.String(40), nullable=False),
        sa.Column("language", sa.String(2), nullable=False),
        sa.Column("licence_note", sa.Text, nullable=False))
    op.create_table(
        "passages",
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("source_id", sa.String(80), sa.ForeignKey("sources.id"), nullable=False),
        sa.Column("disease_class", sa.String(80), nullable=False, index=True),
        sa.Column("crop", sa.String(40), nullable=False, index=True),
        sa.Column("part", sa.String(12), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("active", sa.Boolean, nullable=False),
        sa.Column("embedding_model", sa.Text, nullable=False),
        sa.Column("embedding", Vector(), nullable=False))
    op.create_table(
        "baseline_advice",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("disease_class", sa.String(80), nullable=False, index=True),
        sa.Column("language", sa.String(2), nullable=False),
        sa.Column("part", sa.String(12), nullable=False),
        sa.Column("type", sa.String(12), nullable=False),
        sa.Column("item_no", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("passage_id", sa.String(40), sa.ForeignKey("passages.id"), nullable=False))
    op.create_table(
        "advice",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("diagnosis_id", UUID(as_uuid=True),
                  sa.ForeignKey("diagnoses.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("language", sa.String(2), nullable=False),
        sa.Column("mode", sa.String(8), nullable=False),
        sa.Column("llm_model", sa.Text),
        sa.Column("items", JSONB, nullable=False),
        created())
    op.create_table(
        "advice_references",
        sa.Column("advice_id", UUID(as_uuid=True), sa.ForeignKey("advice.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("item_no", sa.Integer, primary_key=True),
        sa.Column("passage_id", sa.String(40), sa.ForeignKey("passages.id"), primary_key=True))


def downgrade():
    for table in ("advice_references", "advice", "baseline_advice", "passages", "sources",
                  "diagnoses", "users"):
        op.drop_table(table)
