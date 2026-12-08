from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261207_0002"
down_revision = "20261206_0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "registered_models",
        sa.Column("health_check_url", sa.String(500), nullable=True),
    )
    op.create_table(
        "model_health_checks",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
        ),
        sa.Column(
            "model_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey(
                "registered_models.id",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("http_status_code", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("error_message", sa.String(1000), nullable=True),
        sa.Column(
            "checked_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_model_health_checks_model_checked",
        "model_health_checks",
        ["model_id", "checked_at"],
    )


def downgrade():
    op.drop_index(
        "ix_model_health_checks_model_checked",
        table_name="model_health_checks",
    )
    op.drop_table("model_health_checks")
    op.drop_column("registered_models", "health_check_url")
