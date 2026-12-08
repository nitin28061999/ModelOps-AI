
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261208_0003"
down_revision = "20261207_0002"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "model_inference_events",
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
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("http_status_code", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(100), nullable=True),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('success', 'error')",
            name="ck_model_inference_events_status",
        ),
        sa.CheckConstraint(
            "latency_ms >= 0",
            name="ck_model_inference_events_latency_nonnegative",
        ),
    )

    op.create_index(
        "ix_model_inference_events_model_recorded",
        "model_inference_events",
        ["model_id", "recorded_at"],
    )


def downgrade():
    op.drop_index(
        "ix_model_inference_events_model_recorded",
        table_name="model_inference_events",
    )
    op.drop_table("model_inference_events")
