
import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.services.url_validation import validate_health_check_url
from app.db.models import RegisteredModel
from app.services.tracking import log_registration

logger = logging.getLogger(__name__)


class DuplicateModelVersionError(Exception):
    """Raised when a model name and version already exist."""


class TrackingRetryNotAllowedError(Exception):
    """Raised when tracking cannot be retried for the current model state."""


def create_model(db: Session, payload: dict) -> RegisteredModel:
    health_check_url = payload.get("health_check_url")
    if health_check_url is not None:
        validate_health_check_url(str(health_check_url))

    record = RegisteredModel(**payload)
    db.add(record)

    # First commit: persist the registry record independently of MLflow.
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateModelVersionError from exc

    db.refresh(record)

    # Second phase: attempt external MLflow tracking.
    try:
        run_id = log_registration(
            payload,
            registration_id=str(record.id),
        )

        record.mlflow_run_id = run_id
        record.tracking_status = "tracked"

        logger.info(
            "MLflow tracking succeeded for model=%s version=%s run_id=%s",
            record.name,
            record.version,
            run_id,
        )

    except Exception:
        record.tracking_status = "failed"

        logger.exception(
            "MLflow tracking failed for model=%s version=%s. "
            "The PostgreSQL registry record remains persisted.",
            record.name,
            record.version,
        )

    # Persist tracking outcome independently.
    db.commit()
    db.refresh(record)

    return record


def retry_tracking(db: Session, model_id) -> RegisteredModel | None:
    """Retry MLflow tracking for a failed registration."""

    statement = (
        select(RegisteredModel)
        .where(RegisteredModel.id == model_id)
        .with_for_update()
    )

    record = db.scalar(statement)

    if record is None:
        return None

    # A concurrent retry may already have succeeded while this request
    # was waiting for the row lock.
    if record.tracking_status == "tracked":
        db.commit()
        return record

    if record.tracking_status != "failed":
        db.rollback()
        raise TrackingRetryNotAllowedError(
            f"Tracking cannot be retried while status is "
            f"'{record.tracking_status}'. Only failed registrations "
            f"can be retried."
        )

    model_data = {
        "name": record.name,
        "version": record.version,
        "framework": record.framework,
        "task_type": record.task_type,
        "source_repository": record.source_repository,
    }

    try:
        run_id = log_registration(
            model_data,
            registration_id=str(record.id),
        )

        record.mlflow_run_id = run_id
        record.tracking_status = "tracked"

        logger.info(
            "MLflow tracking retry succeeded for model=%s "
            "version=%s run_id=%s",
            record.name,
            record.version,
            run_id,
        )

    except Exception:
        record.tracking_status = "failed"

        logger.exception(
            "MLflow tracking retry failed for model=%s version=%s.",
            record.name,
            record.version,
        )

    db.commit()
    db.refresh(record)

    return record


def list_models(db: Session) -> list[RegisteredModel]:
    statement = select(RegisteredModel).order_by(
        RegisteredModel.created_at.desc()
    )
    return list(db.scalars(statement))


def get_model(db: Session, model_id) -> RegisteredModel | None:
    return db.get(RegisteredModel, model_id)


def update_health_check_url(
    db: Session,
    model_id,
    health_check_url: str | None,
) -> RegisteredModel | None:
    """Update the health-check URL for a registered model."""

    record = get_model(db, model_id)

    if record is None:
        return None

    if health_check_url is not None:
        validate_health_check_url(str(health_check_url))

    record.health_check_url = health_check_url

    db.commit()
    db.refresh(record)

    logger.info(
        "Updated model health-check URL: model=%s configured=%s",
        record.name,
        health_check_url is not None,
    )

    return record
