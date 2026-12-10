
"""Alert rule management and model incident lifecycle."""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AlertRule, ModelAlert, RegisteredModel

ACTIVE_STATUSES = ("open", "acknowledged")


class AlertNotFoundError(Exception):
    """Raised when an alert does not exist."""


class InvalidAlertStateError(Exception):
    """Raised when an alert lifecycle transition is invalid."""


def _now() -> datetime:
    return datetime.now(UTC)


def create_alert_rule(db: Session, payload: dict) -> AlertRule:
    """Create one alert rule for a model and condition."""

    rule = AlertRule(**payload)
    db.add(rule)

    try:
        db.commit()
        db.refresh(rule)
    except Exception:
        db.rollback()
        raise

    return rule


def list_alert_rules(
    db: Session,
    model_id: UUID | None = None,
) -> list[AlertRule]:
    """List alert rules, optionally filtered by model."""

    statement = select(AlertRule)

    if model_id is not None:
        statement = statement.where(AlertRule.model_id == model_id)

    statement = statement.order_by(AlertRule.created_at.desc())

    return list(db.scalars(statement))


def get_alert_rule(
    db: Session,
    rule_id: UUID,
) -> AlertRule | None:
    return db.get(AlertRule, rule_id)


def update_alert_rule(
    db: Session,
    rule_id: UUID,
    updates: dict,
) -> AlertRule | None:
    """Update a rule's severity or enabled state."""

    rule = db.get(AlertRule, rule_id)

    if rule is None:
        return None

    for field, value in updates.items():
        if value is not None:
            setattr(rule, field, value)

    try:
        db.commit()
        db.refresh(rule)
    except Exception:
        db.rollback()
        raise

    return rule


def get_alert(
    db: Session,
    alert_id: UUID,
) -> ModelAlert | None:
    return db.get(ModelAlert, alert_id)


def list_alerts(
    db: Session,
    model_id: UUID | None = None,
    status: str | None = None,
    severity: str | None = None,
    limit: int = 50,
) -> list[ModelAlert]:
    """List incidents with optional filters."""

    statement = select(ModelAlert)

    if model_id is not None:
        statement = statement.where(ModelAlert.model_id == model_id)

    if status is not None:
        statement = statement.where(ModelAlert.status == status)

    if severity is not None:
        statement = statement.where(ModelAlert.severity == severity)

    statement = (
        statement
        .order_by(ModelAlert.last_triggered_at.desc())
        .limit(limit)
    )

    return list(db.scalars(statement))


def acknowledge_alert(
    db: Session,
    alert_id: UUID,
) -> ModelAlert:
    """Acknowledge an active incident."""

    alert = db.get(ModelAlert, alert_id)

    if alert is None:
        raise AlertNotFoundError

    if alert.status == "resolved":
        raise InvalidAlertStateError(
            "A resolved alert cannot be acknowledged"
        )

    if alert.status == "open":
        alert.status = "acknowledged"
        alert.acknowledged_at = _now()

        try:
            db.commit()
            db.refresh(alert)
        except Exception:
            db.rollback()
            raise

    return alert


def resolve_alert(
    db: Session,
    alert_id: UUID,
) -> ModelAlert:
    """Manually resolve an incident."""

    alert = db.get(ModelAlert, alert_id)

    if alert is None:
        raise AlertNotFoundError

    if alert.status != "resolved":
        alert.status = "resolved"
        alert.resolved_at = _now()

        try:
            db.commit()
            db.refresh(alert)
        except Exception:
            db.rollback()
            raise

    return alert


def _lock_model(db: Session, model_id: UUID) -> bool:
    """Serialize incident evaluation for a model on PostgreSQL."""

    statement = (
        select(RegisteredModel.id)
        .where(RegisteredModel.id == model_id)
        .with_for_update()
    )

    return db.scalar(statement) is not None


def _get_active_alert(
    db: Session,
    model_id: UUID,
    condition: str,
) -> ModelAlert | None:
    statement = (
        select(ModelAlert)
        .where(
            ModelAlert.model_id == model_id,
            ModelAlert.condition == condition,
            ModelAlert.status.in_(ACTIVE_STATUSES),
        )
        .order_by(ModelAlert.first_triggered_at.desc())
        .limit(1)
    )

    return db.scalar(statement)


def _resolve_condition(
    db: Session,
    model_id: UUID,
    condition: str,
) -> None:
    """Resolve any active incident for a recovered condition."""

    alert = _get_active_alert(db, model_id, condition)

    if alert is None:
        return

    alert.status = "resolved"
    alert.resolved_at = _now()


def _trigger_condition(
    db: Session,
    rule: AlertRule,
    source_health_check_id: UUID | None = None,
    source_drift_report_id: UUID | None = None,
) -> ModelAlert:  # sourcery skip: move-assign
    """Create an incident or update its existing active instance."""

    now = _now()

    alert = _get_active_alert(
        db,
        rule.model_id,
        rule.condition,
    )

    title_by_condition = {
        "health_unhealthy": "Model health check failed",
        "drift_warning": "Model drift warning detected",
        "drift_critical": "Critical model drift detected",
    }

    description_by_condition = {
        "health_unhealthy": (
            "The latest model health check reported an unhealthy status."
        ),
        "drift_warning": (
            "The latest drift evaluation reported warning-level drift."
        ),
        "drift_critical": (
            "The latest drift evaluation reported critical drift."
        ),
    }

    if alert is None:
        alert = ModelAlert(
            model_id=rule.model_id,
            rule_id=rule.id,
            condition=rule.condition,
            severity=rule.severity,
            status="open",
            title=title_by_condition[rule.condition],
            description=description_by_condition[rule.condition],
            source_health_check_id=source_health_check_id,
            source_drift_report_id=source_drift_report_id,
            first_triggered_at=now,
            last_triggered_at=now,
        )
        db.add(alert)
    else:
        alert.rule_id = rule.id
        alert.severity = rule.severity
        alert.last_triggered_at = now
        alert.source_health_check_id = source_health_check_id
        alert.source_drift_report_id = source_drift_report_id

    return alert


def evaluate_health_check_alert(
    db: Session,
    health_check,
) -> ModelAlert | None:
    """Evaluate an already-persisted health check against its rule."""

    try:
        if not _lock_model(db, health_check.model_id):
            db.rollback()
            return None

        condition = "health_unhealthy"

        rule = db.scalar(
            select(AlertRule).where(
                AlertRule.model_id == health_check.model_id,
                AlertRule.condition == condition,
            )
        )

        if health_check.status != "unhealthy":
            _resolve_condition(db, health_check.model_id, condition)
            db.commit()
            return None

        if rule is None or not rule.enabled:
            db.commit()
            return None

        alert = _trigger_condition(
            db,
            rule,
            source_health_check_id=health_check.id,
        )

        db.commit()
        db.refresh(alert)
        return alert

    except Exception:
        db.rollback()
        raise


def evaluate_drift_report_alerts(
    db: Session,
    report,
) -> list[ModelAlert]:  # sourcery skip: extract-method
    """Evaluate a persisted drift report against configured rules."""

    if report.status not in ("stable", "warning", "critical"):
        raise ValueError("Unsupported drift report status")

    try:
        if not _lock_model(db, report.model_id):
            db.rollback()
            return []

        triggered = []

        conditions = {
            "drift_warning": "warning",
            "drift_critical": "critical",
        }

        for condition, expected_status in conditions.items():
            rule = db.scalar(
                select(AlertRule).where(
                    AlertRule.model_id == report.model_id,
                    AlertRule.condition == condition,
                )
            )

            if report.status == expected_status:
                if rule is not None and rule.enabled:
                    alert = _trigger_condition(
                        db,
                        rule,
                        source_drift_report_id=report.id,
                    )
                    triggered.append(alert)
            else:
                _resolve_condition(
                    db,
                    report.model_id,
                    condition,
                )

        db.commit()

        for alert in triggered:
            db.refresh(alert)

        return triggered

    except Exception:
        db.rollback()
        raise
