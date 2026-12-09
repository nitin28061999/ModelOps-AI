from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from app.services.url_validation import validate_health_check_url


class ModelCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    version: str = Field(min_length=1, max_length=40)
    framework: str = Field(min_length=2, max_length=60)
    task_type: str = Field(min_length=2, max_length=60)
    source_repository: HttpUrl | None = None
    inference_url: HttpUrl | None = None
    health_check_url: HttpUrl | None = None
    artifact_uri: str | None = Field(default=None, max_length=1000)
    input_schema: dict = Field(default_factory=dict)
    metadata_json: dict = Field(default_factory=dict)
    @field_validator("health_check_url")
    @classmethod
    def validate_health_url(cls, value: HttpUrl | None) -> HttpUrl | None:
        if value is not None:
            validate_health_check_url(str(value))
        return value

class HealthCheckURLUpdate(BaseModel):
    health_check_url: HttpUrl | None
    @field_validator("health_check_url")
    @classmethod
    def validate_health_url(cls, value: HttpUrl | None) -> HttpUrl | None:
        if value is not None:
            validate_health_check_url(str(value))
        return value

class HealthCheckRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    status: str
    http_status_code: int | None
    latency_ms: float | None
    error_message: str | None
    checked_at: datetime


class HealthSummary(BaseModel):
    total_models: int
    configured_models: int
    unconfigured_models: int
    healthy_models: int
    unhealthy_models: int
    unknown_models: int


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    version: str
    framework: str
    task_type: str
    source_repository: str | None
    inference_url: str | None
    health_check_url: str | None
    artifact_uri: str | None
    input_schema: dict
    metadata_json: dict
    mlflow_run_id: str | None
    tracking_status: str
    created_at: datetime


class InferenceEventCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latency_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )
    status: Literal["success", "error"]
    http_status_code: int | None = Field(
        default=None,
        ge=100,
        le=599,
    )
    error_type: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$",
    )


class InferenceEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    latency_ms: float
    status: Literal["success", "error"]
    http_status_code: int | None
    error_type: str | None
    recorded_at: datetime


class InferenceSummary(BaseModel):
    window: Literal["1h", "24h", "7d", "30d"]
    total_requests: int
    successful_requests: int
    failed_requests: int
    success_rate: float
    average_latency_ms: float | None
    p95_latency_ms: float | None
    min_latency_ms: float | None
    max_latency_ms: float | None


class InferenceTrend(BaseModel):
    bucket_start: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_latency_ms: float
    error_rate: float
