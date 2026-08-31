"""Persist provenance for fetched Federal Register body text."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0005_altsignal_body_prov"
down_revision: Union[str, Sequence[str], None] = "0004_altsignal_doc_text"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "altsignal_documents",
        sa.Column("body_source_name", sa.String(length=100), nullable=True),
    )
    op.add_column("altsignal_documents", sa.Column("body_source_url", sa.Text(), nullable=True))
    op.add_column(
        "altsignal_documents",
        sa.Column("body_retrieved_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "altsignal_documents",
        sa.Column("body_checksum", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "altsignal_documents",
        sa.Column("body_record_id", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "altsignal_documents",
        sa.Column("body_field_path", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("altsignal_documents", "body_field_path")
    op.drop_column("altsignal_documents", "body_record_id")
    op.drop_column("altsignal_documents", "body_checksum")
    op.drop_column("altsignal_documents", "body_retrieved_at")
    op.drop_column("altsignal_documents", "body_source_url")
    op.drop_column("altsignal_documents", "body_source_name")
