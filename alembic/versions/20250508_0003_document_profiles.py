"""Add document profile metadata."""

from alembic import op
import sqlalchemy as sa


revision = "20250508_0003"
down_revision = "20250508_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("summary_text", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("keyphrases", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("documents", sa.Column("entities", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("documents", sa.Column("section_titles", sa.JSON(), nullable=False, server_default="[]"))

    op.alter_column("documents", "keyphrases", server_default=None)
    op.alter_column("documents", "entities", server_default=None)
    op.alter_column("documents", "section_titles", server_default=None)


def downgrade() -> None:
    op.drop_column("documents", "section_titles")
    op.drop_column("documents", "entities")
    op.drop_column("documents", "keyphrases")
    op.drop_column("documents", "summary_text")
