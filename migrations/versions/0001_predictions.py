"""Создание таблицы истории прогнозов."""

import sqlalchemy as sa
from alembic import op

revision = "0001_predictions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("return_1d", sa.Float(), nullable=False),
        sa.Column("volatility_7d", sa.Float(), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
    )
    op.create_index("ix_predictions_as_of", "predictions", ["as_of"])


def downgrade() -> None:
    op.drop_index("ix_predictions_as_of", table_name="predictions")
    op.drop_table("predictions")
