import logging
import time

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.db.models import ModelHealthCheck, RegisteredModel
from app.db.session import SessionLocal
from app.services.alerting import evaluate_health_check_alert
from app.services.health import check_endpoint

settings = Settings()
logger = logging.getLogger(__name__)


def run_monitoring_cycle() -> dict:
    """Check every registered model with a configured health URL."""
    with SessionLocal() as db:
        models = db.execute(
            select(
                RegisteredModel.id,
                RegisteredModel.name,
                RegisteredModel.health_check_url,
            ).where(RegisteredModel.health_check_url.is_not(None))
        ).all()

    checked = 0
    unhealthy = 0
    persistence_errors = 0

    for model_id, model_name, health_url in models:
        try:
            result = check_endpoint(health_url) # pyright: ignore[reportArgumentType]
        except Exception as exc:  # noqa: BLE001 - isolate unexpected health check failures
            logger.warning(
                "Unexpected health check error for %s: %s",
                model_name,
                type(exc).__name__,
            )
            result = {
                "status": "unhealthy",
                "http_status_code": None,
                "latency_ms": None,
                "error_message": (
                    f"Unexpected health check error: "
                    f"{type(exc).__name__}"
                ),
            }

        try:
            with SessionLocal() as db:
                health_check = ModelHealthCheck(
                    model_id=model_id,
                    **result,
                )
                db.add(health_check)
                db.commit()
                db.refresh(health_check)
                try:
                    evaluate_health_check_alert(db, health_check)
                except Exception:
                    logger.exception(
                        "Failed to evaluate health alert for %s",
                        model_name,
                    )
        except SQLAlchemyError:
            persistence_errors += 1
            logger.exception(
                "Failed to persist health check for %s",
                model_name,
            )
            continue

        checked += 1
        if result["status"] != "healthy":
            unhealthy += 1
        logger.info(
            "Model health check completed: model=%s status=%s "
            "http_status_code=%s latency_ms=%s",
            model_name,
            result["status"],
            result["http_status_code"],
            result["latency_ms"],
        )

    summary = {
        "checked": checked,
        "unhealthy": unhealthy,
        "persistence_errors": persistence_errors,
    }
    logger.info(
        "Model health monitoring cycle completed: "
        "checked=%s unhealthy=%s persistence_errors=%s",
        checked,
        unhealthy,
        persistence_errors,
    )
    return summary


def run_worker() -> None:
    """Run monitoring cycles at the configured interval."""

    interval = max(
        1.0,
        settings.health_check_interval_seconds,
    )

    logger.info(
        "Model health monitoring worker started: interval=%s seconds",
        interval,
    )

    while True:
        try:
            run_monitoring_cycle()
        except Exception:
            logger.exception(
                "Monitoring cycle failed unexpectedly"
            )

        time.sleep(interval)
if __name__ == "__main__":
    from app.logging_config import configure_logging

    configure_logging(settings.log_level)
    run_worker()
