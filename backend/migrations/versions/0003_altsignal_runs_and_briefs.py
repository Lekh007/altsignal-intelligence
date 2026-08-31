"""persist AltSignal model runs and verified briefs

Revision ID: 0003_altsignal_runs_and_briefs
Revises: 0001_altsignal
Create Date: 2026-08-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0003_altsignal_runs_and_briefs"
down_revision: Union[str, Sequence[str], None] = "0001_altsignal"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "altsignal_model_runs",
        sa.Column("run_id", sa.String(length=255), nullable=False),
        sa.Column("snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_framework", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=255), nullable=False),
        sa.Column("target_series", sa.String(length=255), nullable=False),
        sa.Column("evaluation_points", sa.Integer(), nullable=False),
        sa.Column("train_points", sa.Integer(), nullable=False),
        sa.Column("validation_points", sa.Integer(), nullable=False),
        sa.Column("test_points", sa.Integer(), nullable=False),
        sa.Column("model_mae", sa.Float(), nullable=False),
        sa.Column("model_rmse", sa.Float(), nullable=False),
        sa.Column("naive_mae", sa.Float(), nullable=False),
        sa.Column("naive_rmse", sa.Float(), nullable=False),
        sa.Column("seasonal_naive_mae", sa.Float(), nullable=False),
        sa.Column("seasonal_naive_rmse", sa.Float(), nullable=False),
        sa.Column("directional_accuracy", sa.Float(), nullable=False),
        sa.Column("latest_anomaly_score", sa.Float(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(length=128), nullable=True),
        sa.Column("checkpoint_reload_verified", sa.Boolean(), nullable=False),
        sa.Column("feature_names_json", sa.Text(), nullable=False),
        sa.Column("predictions_json", sa.Text(), nullable=False),
        sa.Column("next_forecast_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["snapshot_id"], ["altsignal_snapshots.snapshot_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_table(
        "altsignal_briefs",
        sa.Column("brief_id", sa.String(length=64), nullable=False),
        sa.Column("snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("model_provider", sa.String(length=255), nullable=False),
        sa.Column("model_version", sa.String(length=255), nullable=False),
        sa.Column("retriever_version", sa.String(length=255), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["snapshot_id"], ["altsignal_snapshots.snapshot_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("brief_id"),
    )


def downgrade() -> None:
    op.drop_table("altsignal_briefs")
    op.drop_table("altsignal_model_runs")
