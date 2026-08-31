"""Store fetched Federal Register body text for local retrieval."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0004_altsignal_doc_text"
down_revision: Union[str, Sequence[str], None] = "0003_altsignal_runs_and_briefs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "altsignal_documents",
        sa.Column("body_text", sa.Text(), nullable=False, server_default=""),
    )
    op.alter_column("altsignal_documents", "body_text", server_default=None)


def downgrade() -> None:
    op.drop_column("altsignal_documents", "body_text")
