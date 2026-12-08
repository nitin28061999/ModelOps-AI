
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    health_check_timeout_seconds: float = float(
        os.getenv("HEALTH_CHECK_TIMEOUT_SECONDS", "5")
    )
    health_check_interval_seconds: float = float(
        os.getenv("HEALTH_CHECK_INTERVAL_SECONDS", "60")
    )
    health_check_allowed_origins: str = os.getenv(
        "HEALTH_CHECK_ALLOWED_ORIGINS",
        "http://host.docker.internal:8001",
    )
    app_name: str = os.getenv("APP_NAME", "ModelOps AI")
    environment: str = os.getenv("ENVIRONMENT", "local")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://modelops:modelops_dev_only@localhost:5432/modelops_app",
    )

    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000",
    )

    smartdemand_api_url: str = os.getenv(
        "SMARTDEMAND_API_URL",
        "http://localhost:8001",
    )

    smartdemand_api_key: str = os.getenv("SMARTDEMAND_API_KEY", "")
    modelops_api_key: str = field(
        default_factory=lambda: os.getenv("MODELOPS_API_KEY", "")
    )
