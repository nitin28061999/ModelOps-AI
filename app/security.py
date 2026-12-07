
import secrets

from fastapi import Header, HTTPException, status

from app.config import Settings


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Validate the ModelOps API key."""

    settings = Settings()

    if not settings.modelops_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured",
        )

    if (
        x_api_key is None
        or not secrets.compare_digest(
            x_api_key,
            settings.modelops_api_key,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
