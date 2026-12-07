from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

class ModelCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    version: str = Field(min_length=1, max_length=40)
    framework: str = Field(min_length=2, max_length=60)
    task_type: str = Field(min_length=2, max_length=60)
    source_repository: HttpUrl | None = None
    inference_url: HttpUrl | None = None
    artifact_uri: str | None = Field(default=None, max_length=1000)
    input_schema: dict = Field(default_factory=dict)
    metadata_json: dict = Field(default_factory=dict)

class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    version: str
    framework: str
    task_type: str
    source_repository: str | None
    inference_url: str | None
    artifact_uri: str | None
    input_schema: dict
    metadata_json: dict
    mlflow_run_id: str | None
    tracking_status: str
    created_at: datetime
