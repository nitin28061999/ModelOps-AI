from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictFloat,
    field_validator,
    model_validator,
)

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

class DriftFeatureProfile(BaseModel):
    """Reference distribution for one numerical feature."""

    model_config = ConfigDict(extra="forbid")

    bin_edges: list[StrictFloat] = Field(min_length=2, max_length=101)
    counts: list[Annotated[int, Field(strict=True, ge=0)]] = Field(
        min_length=1,
        max_length=100,
    )

    @model_validator(mode="after")
    def validate_distribution(self):
        if len(self.counts) != len(self.bin_edges) - 1:
            raise ValueError("Counts must match the number of bins")

        if any(
            right <= left
            for left, right in zip(self.bin_edges, self.bin_edges[1:])
        ):
            raise ValueError("Bin edges must be strictly increasing")

        if sum(self.counts) <= 0:
            raise ValueError("Reference counts must have a positive total")

        return self


class DriftProfileCreate(BaseModel):
    """Create or replace a model's reference drift profile."""

    model_config = ConfigDict(extra="forbid")

    feature_profiles: dict[str, DriftFeatureProfile] = Field(
        min_length=1,
        max_length=100,
    )
    warning_threshold: StrictFloat = Field(
        default=0.10,
        ge=0,
        allow_inf_nan=False,
    )
    critical_threshold: StrictFloat = Field(
        default=0.20,
        gt=0,
        allow_inf_nan=False,
    )

    @field_validator("feature_profiles")
    @classmethod
    def validate_feature_names(cls, value):
        for name in value:
            if not name or len(name) > 100:
                raise ValueError(
                    "Feature names must contain 1 to 100 characters"
                )
        return value

    @model_validator(mode="after")
    def validate_thresholds(self):
        if self.critical_threshold <= self.warning_threshold:
            raise ValueError(
                "critical_threshold must be greater than warning_threshold"
            )
        return self


class DriftEvaluationCreate(BaseModel):
    """Current aggregate histogram counts for drift evaluation."""

    model_config = ConfigDict(extra="forbid")

    current_distributions: dict[
        str,
        list[Annotated[int, Field(strict=True, ge=0)]],
    ] = Field(min_length=1, max_length=100)

    @field_validator("current_distributions")
    @classmethod
    def validate_current_features(cls, value):
        for name, counts in value.items():
            if not name or len(name) > 100:
                raise ValueError(
                    "Feature names must contain 1 to 100 characters"
                )

            if not counts or len(counts) > 100:
                raise ValueError(
                    "Each feature must contain 1 to 100 bin counts"
                )

        return value


class DriftProfileRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    feature_profiles: dict
    warning_threshold: float
    critical_threshold: float
    created_at: datetime
    updated_at: datetime


class DriftReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    status: Literal["stable", "warning", "critical"]
    feature_scores: dict
    sample_size: int
    evaluated_at: datetime

class AlertRuleCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: UUID
    condition: Literal[
        "health_unhealthy",
        "drift_warning",
        "drift_critical",
    ]
    severity: Literal["warning", "critical"]
    enabled: bool = True


class AlertRuleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["warning", "critical"] | None = None
    enabled: bool | None = None

    @model_validator(mode="after")
    def validate_update_fields(self):
        if self.severity is None and self.enabled is None:
            raise ValueError("At least one update field is required")
        return self


class AlertRuleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    condition: Literal[
        "health_unhealthy",
        "drift_warning",
        "drift_critical",
    ]
    severity: Literal["warning", "critical"]
    enabled: bool
    created_at: datetime
    updated_at: datetime


class ModelAlertRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    rule_id: UUID | None
    condition: Literal[
        "health_unhealthy",
        "drift_warning",
        "drift_critical",
    ]
    severity: Literal["warning", "critical"]
    status: Literal["open", "acknowledged", "resolved"]
    title: str
    description: str
    source_health_check_id: UUID | None
    source_drift_report_id: UUID | None
    first_triggered_at: datetime
    last_triggered_at: datetime
    acknowledged_at: datetime | None
    resolved_at: datetime | None
