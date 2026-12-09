
from datetime import datetime, timedelta, timezone
from math import ceil, floor
from uuid import UUID

from sqlalchemy import String, case, cast, func, select
from sqlalchemy.orm import Session

from app.db.models import ModelInferenceEvent


WINDOWS = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}


def _get_cutoff(window: str) -> datetime:
    """Return the UTC cutoff for a supported analytics window."""

    if window not in WINDOWS:
        raise ValueError(f"Unsupported analytics window: {window}")

    return datetime.now(timezone.utc) - WINDOWS[window]


def _calculate_percentile(
    values: list[float],
    percentile: float,
) -> float | None:
    """Calculate a continuous percentile using linear interpolation."""

    if not values:
        return None

    position = (len(values) - 1) * percentile
    lower = floor(position)
    upper = ceil(position)

    if lower == upper:
        return float(values[lower])

    fraction = position - lower

    return float(
        values[lower]
        + (values[upper] - values[lower]) * fraction
    )


def get_inference_summary(
    db: Session,
    model_id: UUID,
    window: str = "24h",
) -> dict:
    """Return aggregated inference metrics for a model."""

    cutoff = _get_cutoff(window)

    filters = (
        ModelInferenceEvent.model_id == model_id,
        ModelInferenceEvent.recorded_at >= cutoff,
    )

    statement = select(
        func.count().label("total_requests"),
        func.sum(
            case(
                (ModelInferenceEvent.status == "success", 1),
                else_=0,
            )
        ).label("successful_requests"),
        func.sum(
            case(
                (ModelInferenceEvent.status == "error", 1),
                else_=0,
            )
        ).label("failed_requests"),
        func.avg(ModelInferenceEvent.latency_ms).label("average_latency_ms"),
        func.min(ModelInferenceEvent.latency_ms).label("min_latency_ms"),
        func.max(ModelInferenceEvent.latency_ms).label("max_latency_ms"),
    ).where(*filters)

    result = db.execute(statement).one()

    total = result.total_requests or 0
    successful = result.successful_requests or 0
    failed = result.failed_requests or 0

    average_latency = (
        float(result.average_latency_ms)
        if result.average_latency_ms is not None
        else None
    )

    min_latency = (
        float(result.min_latency_ms)
        if result.min_latency_ms is not None
        else None
    )

    max_latency = (
        float(result.max_latency_ms)
        if result.max_latency_ms is not None
        else None
    )

    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        percentile_statement = (
            select(
                func.percentile_cont(0.95).within_group(
                    ModelInferenceEvent.latency_ms
                )
            )
            .where(*filters)
        )

        p95_latency = db.scalar(percentile_statement)

        if p95_latency is not None:
            p95_latency = float(p95_latency)

    else:
        latency_statement = (
            select(ModelInferenceEvent.latency_ms)
            .where(*filters)
            .order_by(ModelInferenceEvent.latency_ms)
        )

        latencies = [
            float(value)
            for value in db.scalars(latency_statement)
        ]

        p95_latency = _calculate_percentile(latencies, 0.95)

    success_rate = (
        (successful / total) * 100
        if total
        else 0.0
    )

    return {
        "window": window,
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": failed,
        "success_rate": round(success_rate, 2),
        "average_latency_ms": average_latency,
        "p95_latency_ms": p95_latency,
        "min_latency_ms": min_latency,
        "max_latency_ms": max_latency,
    }


def get_inference_trends(
    db: Session,
    model_id: UUID,
    window: str = "24h",
) -> list[dict]:
    """Return time-bucketed inference metrics for a model."""

    cutoff = _get_cutoff(window)
    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        bucket_unit = {
            "1h": "minute",
            "24h": "hour",
            "7d": "day",
            "30d": "day",
        }[window]

        bucket = cast(
            func.date_trunc(
                bucket_unit,
                ModelInferenceEvent.recorded_at,
            ),
            String,
        )

    else:
        bucket_format = {
            "1h": "%Y-%m-%d %H:%M",
            "24h": "%Y-%m-%d %H",
            "7d": "%Y-%m-%d",
            "30d": "%Y-%m-%d",
        }[window]

        bucket = func.strftime(
            bucket_format,
            ModelInferenceEvent.recorded_at,
        )

    total_requests = func.count()

    successful_requests = func.sum(
        case(
            (ModelInferenceEvent.status == "success", 1),
            else_=0,
        )
    )

    failed_requests = func.sum(
        case(
            (ModelInferenceEvent.status == "error", 1),
            else_=0,
        )
    )

    statement = (
        select(
            bucket.label("bucket_start"),
            total_requests.label("total_requests"),
            successful_requests.label("successful_requests"),
            failed_requests.label("failed_requests"),
            func.avg(
                ModelInferenceEvent.latency_ms
            ).label("average_latency_ms"),
        )
        .where(
            ModelInferenceEvent.model_id == model_id,
            ModelInferenceEvent.recorded_at >= cutoff,
        )
        .group_by(bucket)
        .order_by(bucket)
    )

    results = db.execute(statement).all()

    trends = []

    for result in results:
        total = result.total_requests
        failed = result.failed_requests or 0

        trends.append(
            {
                "bucket_start": result.bucket_start,
                "total_requests": total,
                "successful_requests": result.successful_requests or 0,
                "failed_requests": failed,
                "average_latency_ms": float(result.average_latency_ms),
                "error_rate": round((failed / total) * 100, 2),
            }
        )

    return trends
