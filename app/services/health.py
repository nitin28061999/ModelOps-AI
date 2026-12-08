
import logging
from time import perf_counter

import httpx

from app.config import Settings
from app.services.url_validation import validate_health_check_url

logger = logging.getLogger(__name__)


def check_endpoint(url: str) -> dict:
    """Check an inference service health endpoint."""

    try:
        validate_health_check_url(url)
    except ValueError:
        logger.warning(
            "Rejected health check URL outside the configured allowlist"
        )
        return {
            "status": "unhealthy",
            "http_status_code": None,
            "latency_ms": 0.0,
            "error_message": "Health check URL is not permitted",
        }

    settings = Settings()
    started_at = perf_counter()

    try:
        response = httpx.get(
            url,
            timeout=settings.health_check_timeout_seconds,
            follow_redirects=False,
        )

        latency_ms = round(
            (perf_counter() - started_at) * 1000,
            2,
        )

        if 200 <= response.status_code < 300:
            return {
                "status": "healthy",
                "http_status_code": response.status_code,
                "latency_ms": latency_ms,
                "error_message": None,
            }

        return {
            "status": "unhealthy",
            "http_status_code": response.status_code,
            "latency_ms": latency_ms,
            "error_message": (
                f"Health endpoint returned HTTP "
                f"{response.status_code}"
            ),
        }

    except httpx.TimeoutException:
        latency_ms = round(
            (perf_counter() - started_at) * 1000,
            2,
        )

        return {
            "status": "unhealthy",
            "http_status_code": None,
            "latency_ms": latency_ms,
            "error_message": "Health check timed out",
        }

    except httpx.RequestError as exc:
        latency_ms = round(
            (perf_counter() - started_at) * 1000,
            2,
        )

        logger.warning(
            "Health check request failed: %s",
            type(exc).__name__,
        )

        return {
            "status": "unhealthy",
            "http_status_code": None,
            "latency_ms": latency_ms,
            "error_message": (
                f"Health check request failed: "
                f"{type(exc).__name__}"
            ),
        }
