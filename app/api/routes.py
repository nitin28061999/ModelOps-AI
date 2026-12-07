
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import ModelCreate, ModelRead
from app.security import require_api_key
from app.services.registry import (
    DuplicateModelVersionError,
    TrackingRetryNotAllowedError,
    create_model,
    get_model,
    list_models,
    retry_tracking,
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
    except DuplicateModelVersionError:
        raise HTTPException(
            status_code=409,
            detail="This model name and version are already registered",
        )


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
