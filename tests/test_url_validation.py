
import pytest

from app.services.url_validation import validate_health_check_url

ALLOWED_URL = "http://host.docker.internal:8001/health"


def test_allows_configured_health_check_origin():
    validate_health_check_url(ALLOWED_URL)


def test_allows_none_to_clear_health_check_url():
    validate_health_check_url(None)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8001/health",
        "http://127.0.0.1:8001/health",
        "http://192.168.1.10:8001/health",
        "http://host.docker.internal:8000/health",
        "https://host.docker.internal:8001/health",
        "http://host.docker.internal.attacker.example/health",
    ],
)
def test_rejects_unapproved_health_check_origins(url):
    with pytest.raises(ValueError):
        validate_health_check_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://user:password@host.docker.internal:8001/health",
        "http://host.docker.internal:8001/health?token=secret",
        "http://host.docker.internal:8001/health#fragment",
    ],
)
def test_rejects_credentials_query_and_fragment(url):
    with pytest.raises(ValueError):
        validate_health_check_url(url)
