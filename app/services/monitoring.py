
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import ModelHealthCheck, RegisteredModel


def get_latest_health_check(
    db: Session,
    model_id,
) -> ModelHealthCheck | None:
    statement = (
        select(ModelHealthCheck)
        .where(ModelHealthCheck.model_id == model_id)
        .order_by(
            ModelHealthCheck.checked_at.desc(),
            ModelHealthCheck.id.desc(),
        )
        .limit(1)
    )

    return db.scalar(statement)


def list_health_checks(
    db: Session,
    model_id,
    limit: int = 20,
) -> list[ModelHealthCheck]:
    statement = (
        select(ModelHealthCheck)
        .where(ModelHealthCheck.model_id == model_id)
        .order_by(
            ModelHealthCheck.checked_at.desc(),
            ModelHealthCheck.id.desc(),
        )
        .limit(limit)
    )

    return list(db.scalars(statement))


def get_health_summary(db: Session) -> dict:
    # sourcery skip: identity-comprehension
    models = db.execute(
        select(
            RegisteredModel.id,
            RegisteredModel.health_check_url,
        )
    ).all()

    ranked_checks = (
        select(
            ModelHealthCheck.model_id.label("model_id"),
            ModelHealthCheck.status.label("status"),
            func.row_number()
            .over(
                partition_by=ModelHealthCheck.model_id,
                order_by=(
                    ModelHealthCheck.checked_at.desc(),
                    ModelHealthCheck.id.desc(),
                ),
            )
            .label("row_num"),
        )
        .subquery()
    )

    latest_checks = db.execute(
        select(
            ranked_checks.c.model_id,
            ranked_checks.c.status,
        ).where(ranked_checks.c.row_num == 1)
    ).all()

    latest_by_model = {
        model_id: health_status
        for model_id, health_status in latest_checks
    }

    configured_ids = {
        model_id
        for model_id, health_url in models
        if health_url is not None
    }

    configured_statuses = {
        model_id: latest_by_model[model_id]
        for model_id in configured_ids
        if model_id in latest_by_model
    }

    healthy = sum(
        health_status == "healthy"
        for health_status in configured_statuses.values()
    )

    unhealthy = sum(
        health_status == "unhealthy"
        for health_status in configured_statuses.values()
    )

    total = len(models)
    configured = len(configured_ids)

    return {
        "total_models": total,
        "configured_models": configured,
        "unconfigured_models": total - configured,
        "healthy_models": healthy,
        "unhealthy_models": unhealthy,
        "unknown_models": configured - len(configured_statuses),
    }
