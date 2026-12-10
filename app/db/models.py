import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class RegisteredModel(Base):
    __tablename__ = "registered_models"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_registered_model_name_version"),
        Index("ix_registered_models_name", "name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    version: Mapped[str] = mapped_column(String(40), nullable=False)
    framework: Mapped[str] = mapped_column(String(60), nullable=False)
    task_type: Mapped[str] = mapped_column(String(60), nullable=False)
    source_repository: Mapped[str | None] = mapped_column(String(500))
    inference_url: Mapped[str | None] = mapped_column(String(500))
    health_check_url: Mapped[str | None] = mapped_column(String(500))
    artifact_uri: Mapped[str | None] = mapped_column(String(1000))
    input_schema: Mapped[dict] = mapped_column(JSON, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    tracking_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ModelHealthCheck(Base):
    __tablename__ = "model_health_checks"
    __table_args__ = (
        Index(
            "ix_model_health_checks_model_checked",
            "model_id",
            "checked_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    http_status_code: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    error_message: Mapped[str | None] = mapped_column(String(1000))
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ModelInferenceEvent(Base):
    __tablename__ = "model_inference_events"
    __table_args__ = (
        Index(
            "ix_model_inference_events_model_recorded",
            "model_id",
            "recorded_at",
        ),
        CheckConstraint(
            "status IN ('success', 'error')",
            name="ck_model_inference_events_status",
        ),
        CheckConstraint(
            "latency_ms >= 0",
            name="ck_model_inference_events_latency_nonnegative",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    latency_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    http_status_code: Mapped[int | None] = mapped_column(Integer)
    error_type: Mapped[str | None] = mapped_column(String(100))
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ModelDriftProfile(Base):
    __tablename__ = "model_drift_profiles"
    __table_args__ = (
        UniqueConstraint(
            "model_id",
            name="uq_model_drift_profiles_model_id",
        ),
        CheckConstraint(
            "warning_threshold >= 0",
            name="ck_model_drift_profiles_warning_nonnegative",
        ),
        CheckConstraint(
            "critical_threshold > warning_threshold",
            name="ck_model_drift_profiles_critical_gt_warning",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    feature_profiles: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
    )
    warning_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.10,
    )
    critical_threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.20,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ModelDriftReport(Base):
    __tablename__ = "model_drift_reports"
    __table_args__ = (
        Index(
            "ix_model_drift_reports_model_evaluated",
            "model_id",
            "evaluated_at",
        ),
        CheckConstraint(
            "status IN ('stable', 'warning', 'critical')",
            name="ck_model_drift_reports_status",
        ),
        CheckConstraint(
            "sample_size > 0",
            name="ck_model_drift_reports_sample_size_positive",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    feature_scores: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
    )
    sample_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

class AlertRule(Base):
    __tablename__ = "alert_rules"
    __table_args__ = (
        UniqueConstraint(
            "model_id",
            "condition",
            name="uq_alert_rules_model_condition",
        ),
        CheckConstraint(
            "condition IN ('health_unhealthy', 'drift_warning', 'drift_critical')",
            name="ck_alert_rules_condition",
        ),
        CheckConstraint(
            "severity IN ('warning', 'critical')",
            name="ck_alert_rules_severity",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    condition: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
    )
    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    enabled: Mapped[bool] = mapped_column(
        default=True,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ModelAlert(Base):
    __tablename__ = "model_alerts"
    __table_args__ = (
        CheckConstraint(
            "condition IN ('health_unhealthy', 'drift_warning', 'drift_critical')",
            name="ck_model_alerts_condition",
        ),
        CheckConstraint(
            "severity IN ('warning', 'critical')",
            name="ck_model_alerts_severity",
        ),
        CheckConstraint(
            "status IN ('open', 'acknowledged', 'resolved')",
            name="ck_model_alerts_status",
        ),
        CheckConstraint(
            "NOT (source_health_check_id IS NOT NULL AND source_drift_report_id IS NOT NULL)",
            name="ck_model_alerts_single_source",
        ),
        Index(
            "ix_model_alerts_model_status_triggered",
            "model_id",
            "status",
            "last_triggered_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
    )
    rule_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("alert_rules.id", ondelete="SET NULL"),
        nullable=True,
    )
    condition: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
    )
    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="open",
    )
    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        String(2000),
        nullable=False,
    )
    source_health_check_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_health_checks.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_drift_report_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_drift_reports.id", ondelete="SET NULL"),
        nullable=True,
    )
    first_triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    last_triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
