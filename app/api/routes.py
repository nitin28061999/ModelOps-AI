
from typing import Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelDriftReport
from app.db.session import get_db
from app.schemas import (
    DriftEvaluationCreate,
    DriftProfileCreate,
    DriftProfileRead,
    DriftReportRead,
    HealthCheckRead,
    HealthCheckURLUpdate,
    HealthSummary,
    InferenceEventCreate,
    InferenceEventRead,
    InferenceSummary,
    InferenceTrend,
    ModelCreate,
    ModelRead,
)
from app.security import require_api_key
from app.services.drift_monitoring import (
    evaluate_drift,
    upsert_drift_profile,
)
from app.services.inference import record_inference_event
from app.services.inference_analytics import (
    get_inference_summary,
    get_inference_trends,
)
from app.services.monitoring import (
    get_health_summary,
    get_latest_health_check,
    list_health_checks,
)
from app.services.registry import (
    DuplicateModelVersionError,
    TrackingRetryNotAllowedError,
    create_model,
    get_model,
    list_models,
    retry_tracking,
    update_health_check_url,
)

router = APIRouter(
    prefix="/api/v1",
    tags=["Model Registry"],
    dependencies=[Depends(require_api_key)],
)
DB_SESSION_DEPENDENCY = Depends(get_db)


@router.post(
    "/models",
    response_model=ModelRead,
    status_code=status.HTTP_201_CREATED,
)
def register_model(
    payload: ModelCreate,
    db: Session = DB_SESSION_DEPENDENCY,
):
    try:
        return create_model(db, payload.model_dump(mode="json"))
    except DuplicateModelVersionError as e:
        raise HTTPException(
            status_code=409,
            detail="This model name and version are already registered",
        ) from e


@router.get("/models", response_model=list[ModelRead])
def get_models(db: Session = DB_SESSION_DEPENDENCY):
    return list_models(db)


@router.get("/models/{model_id}", response_model=ModelRead)
def get_model_by_id(
    model_id: UUID,
    db: Session = DB_SESSION_DEPENDENCY,
):
    record = get_model(db, model_id)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Model version not found",
        )

    return record


@router.patch(
    "/models/{model_id}/health-check",
    response_model=ModelRead,
)
def update_model_health_check(
    model_id: UUID,
    payload: HealthCheckURLUpdate,
    db: Session = DB_SESSION_DEPENDENCY,
):
    record = update_health_check_url(
        db,
        model_id,
        str(payload.health_check_url)
        if payload.health_check_url is not None
        else None,
    )

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return record


@router.post(
    "/models/{model_id}/tracking/retry",
    response_model=ModelRead,
)
def retry_model_tracking(
    model_id: UUID,
    db: Session = DB_SESSION_DEPENDENCY,
):
    try:
        record = retry_tracking(db, model_id)
    except TrackingRetryNotAllowedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return record


@router.get(
    "/models/{model_id}/health",
    response_model=HealthCheckRead | None,
)
def get_model_latest_health(
    model_id: UUID,
    db: Session = DB_SESSION_DEPENDENCY,
):
    if get_model(db, model_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return get_latest_health_check(db, model_id)


@router.get(
    "/models/{model_id}/health/history",
    response_model=list[HealthCheckRead],
)
def get_model_health_history(
    model_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = DB_SESSION_DEPENDENCY,
):
    if get_model(db, model_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return list_health_checks(db, model_id, limit)


@router.get(
    "/health/summary",
    response_model=HealthSummary,
)
def get_monitoring_summary(
    db: Session = DB_SESSION_DEPENDENCY,
):
    return get_health_summary(db)


@router.post(
    "/models/{model_id}/inference-events",
    response_model=InferenceEventRead,
    status_code=status.HTTP_201_CREATED,
)
def create_model_inference_event(
    model_id: UUID,
    payload: InferenceEventCreate,
    db: Session = DB_SESSION_DEPENDENCY,
):
    event = record_inference_event(
        db,
        model_id,
        payload.model_dump(),
    )

    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return event


@router.get(
    "/models/{model_id}/inference/summary",
    response_model=InferenceSummary,
)
def get_model_inference_summary(
    model_id: UUID,
    window: Literal["1h", "24h", "7d", "30d"] = Query(default="24h"),
    db: Session = DB_SESSION_DEPENDENCY,
):
    if get_model(db, model_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )
    return get_inference_summary(db, model_id, window)


@router.get(
    "/models/{model_id}/inference/trends",
    response_model=list[InferenceTrend],
)
def get_model_inference_trends(
    model_id: UUID,
    window: Literal["1h", "24h", "7d", "30d"] = Query(default="24h"),
    db: Session = DB_SESSION_DEPENDENCY,
):
    if get_model(db, model_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )
    return get_inference_trends(db, model_id, window)


@router.put(
    "/models/{model_id}/drift/profile",
    response_model=DriftProfileRead,
)
def upsert_model_drift_profile(
    model_id: UUID,
    payload: DriftProfileCreate,
    db: Session = DB_SESSION_DEPENDENCY,
):
    profile_data = payload.model_dump(mode="json")

    try:
        profile = upsert_drift_profile(
            db,
            model_id,
            profile_data["feature_profiles"],
            profile_data["warning_threshold"],
            profile_data["critical_threshold"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return profile


@router.post(
    "/models/{model_id}/drift/evaluate",
    response_model=DriftReportRead,
    status_code=status.HTTP_201_CREATED,
)
def evaluate_model_drift(
    model_id: UUID,
    payload: DriftEvaluationCreate,
    db: Session = DB_SESSION_DEPENDENCY,
):
    try:
        report = evaluate_drift(
            db,
            model_id,
            payload.current_distributions,
        )
    except ValueError as exc:
        message = str(exc)
        if message == "Reference drift profile has not been configured":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=message,
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=message,
        ) from exc

    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    return report


@router.get(
    "/models/{model_id}/drift/reports",
    response_model=list[DriftReportRead],
)
def get_model_drift_reports(
    model_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = DB_SESSION_DEPENDENCY,
):
    if get_model(db, model_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model version not found",
        )

    statement = (
        select(ModelDriftReport)
        .where(ModelDriftReport.model_id == model_id)
        .order_by(ModelDriftReport.evaluated_at.desc())
        .limit(limit)
    )
    return list(db.scalars(statement).all())
