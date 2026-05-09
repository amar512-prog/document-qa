"""Add conversation document links for multi-document chat."""

from alembic import op
import sqlalchemy as sa


revision = "20250508_0002"
down_revision = "20250507_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversation_documents",
        sa.Column("conversation_id", sa.String(length=36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("document_id", sa.String(length=36), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("added_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.PrimaryKeyConstraint("conversation_id", "document_id"),
    )
    op.create_index("ix_conversation_documents_document_id", "conversation_documents", ["document_id"])

    op.execute(
        """
        INSERT INTO conversation_documents (conversation_id, document_id, position, added_at)
        SELECT id, document_id, 0, CURRENT_TIMESTAMP
        FROM conversations
        """
    )

    op.alter_column("conversation_documents", "position", server_default=None)
    op.alter_column("conversation_documents", "added_at", server_default=None)


def downgrade() -> None:
    op.drop_index("ix_conversation_documents_document_id", table_name="conversation_documents")
    op.drop_table("conversation_documents")
