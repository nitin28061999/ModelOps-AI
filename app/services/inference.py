
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import ModelInferenceEvent
from app.services.registry import get_model

logger = logging.getLogger(__name__)


def record_inference_event(
    db: Session,
    model_id: UUID,
    payload: dict[str, Any],
) -> ModelInferenceEvent | None:
    """Persist one inference event for a registered model."""

    model = get_model(db, model_id)

    if model is None:
        return None

    event = ModelInferenceEvent(
        model_id=model_id,
        **payload,
    )

    try:
        db.add(event)
        db.commit()
        db.refresh(event)

    except Exception:
        db.rollback()
        logger.exception(
            "Failed to persist inference event for model_id=%s",
            model_id,
        )
        raise

    return event
