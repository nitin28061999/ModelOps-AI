
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "de867ffbfc7c"
down_revision = "20261208_0003"
branch_labels = None
depends_on = None

def upgrade():
    op.create_table(
        "model_drift_profiles",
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
        sa.Column("feature_profiles", sa.JSON(), nullable=False),
        sa.Column(
            "warning_threshold",
            sa.Float(),
            nullable=False,
            server_default="0.10",
        ),
        sa.Column(
            "critical_threshold",
            sa.Float(),
            nullable=False,
            server_default="0.20",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "model_id",
            name="uq_model_drift_profiles_model_id",
        ),
        sa.CheckConstraint(
            "warning_threshold >= 0",
            name="ck_model_drift_profiles_warning_nonnegative",
        ),
        sa.CheckConstraint(
            "critical_threshold > warning_threshold",
            name="ck_model_drift_profiles_critical_gt_warning",
        ),
    )

    op.create_table(
        "model_drift_reports",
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
        sa.Column("feature_scores", sa.JSON(), nullable=False),
        sa.Column("sample_size", sa.Integer(), nullable=False),
        sa.Column(
            "evaluated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('stable', 'warning', 'critical')",
            name="ck_model_drift_reports_status",
        ),
        sa.CheckConstraint(
            "sample_size > 0",
            name="ck_model_drift_reports_sample_size_positive",
        ),
    )

    op.create_index(
        "ix_model_drift_reports_model_evaluated",
        "model_drift_reports",
        ["model_id", "evaluated_at"],
    )

def downgrade():
    op.drop_index(
        "ix_model_drift_reports_model_evaluated",
        table_name="model_drift_reports",
    )
    op.drop_table("model_drift_reports")
    op.drop_table("model_drift_profiles")
