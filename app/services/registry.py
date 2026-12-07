
import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import RegisteredModel
from app.services.tracking import log_registration

logger = logging.getLogger(__name__)


class DuplicateModelVersionError(Exception):
    """Raised when a model name and version already exist."""

    pass


def create_model(db: Session, payload: dict) -> RegisteredModel:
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
        run_id = log_registration(payload)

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


def list_models(db: Session) -> list[RegisteredModel]:
    statement = select(RegisteredModel).order_by(
        RegisteredModel.created_at.desc()
    )
    return list(db.scalars(statement))


def get_model(db: Session, model_id) -> RegisteredModel | None:
    return db.get(RegisteredModel, model_id)
