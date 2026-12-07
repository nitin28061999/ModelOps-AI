from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261206_0001"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    op.create_table(
        "registered_models",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("version", sa.String(40), nullable=False),
        sa.Column("framework", sa.String(60), nullable=False),
        sa.Column("task_type", sa.String(60), nullable=False),
        sa.Column("source_repository", sa.String(500), nullable=True),
        sa.Column("inference_url", sa.String(500), nullable=True),
        sa.Column("artifact_uri", sa.String(1000), nullable=True),
        sa.Column("input_schema", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("mlflow_run_id", sa.String(64), nullable=True),
        sa.Column("tracking_status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("name", "version", name="uq_registered_model_name_version"),
    )
    op.create_index("ix_registered_models_name", "registered_models", ["name"])

def downgrade():
    op.drop_index("ix_registered_models_name", table_name="registered_models")
    op.drop_table("registered_models")
