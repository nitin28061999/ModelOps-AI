
from urllib.parse import urlsplit

from app.config import Settings


def validate_health_check_url(url: str | None) -> None:
    # sourcery skip: extract-method
    """Reject health-check URLs outside the configured origin allowlist."""

    if url is None:
        return

    try:
        parsed = urlsplit(url)

        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Unsupported URL scheme")

        if not parsed.hostname:
            raise ValueError("URL hostname is required")

        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL credentials are not permitted")

        if parsed.query or parsed.fragment:
            raise ValueError("URL query strings and fragments are not permitted")

        port = parsed.port
        effective_port = port or (
            443 if parsed.scheme == "https" else 80
        )

        requested_origin = (
            parsed.scheme.lower(),
            parsed.hostname.lower(),
            effective_port,
        )

        settings = Settings()

        allowed_origins = set()

        for configured_origin in (
            settings.health_check_allowed_origins.split(",")
        ):
            configured_origin = configured_origin.strip()

            if not configured_origin:
                continue

            allowed = urlsplit(configured_origin)

            if (
                allowed.scheme not in {"http", "https"}
                or not allowed.hostname
                or allowed.username is not None
                or allowed.password is not None
                or allowed.path not in {"", "/"}
                or allowed.query
                or allowed.fragment
            ):
                raise RuntimeError(
                    "Invalid health-check origin configuration"
                )

            allowed_port = allowed.port or (
                443 if allowed.scheme == "https" else 80
            )

            allowed_origins.add(
                (
                    allowed.scheme.lower(),
                    allowed.hostname.lower(),
                    allowed_port,
                )
            )

        if requested_origin not in allowed_origins:
            raise ValueError(
                "Health-check URL origin is not permitted"
            )

    except ValueError:
        raise
    except (TypeError, AttributeError) as exc:
        raise ValueError("Invalid health-check URL") from exc
