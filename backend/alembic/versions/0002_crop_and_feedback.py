import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("diagnoses", sa.Column("named_crop", sa.String(40)))
    op.add_column("diagnoses", sa.Column("helpful", sa.Boolean))


def downgrade():
    op.drop_column("diagnoses", "helpful")
    op.drop_column("diagnoses", "named_crop")
