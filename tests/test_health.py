
import httpx
import pytest

from app.services.health import check_endpoint


def test_check_endpoint_returns_healthy(monkeypatch):
    def mock_get(*args, **kwargs):
        return httpx.Response(200, request=httpx.Request("GET", args[0]))

    monkeypatch.setattr(httpx, "get", mock_get)

    result = check_endpoint("http://host.docker.internal:8001/health")

    assert result["status"] == "healthy"
    assert result["http_status_code"] == 200
    assert result["error_message"] is None


def test_check_endpoint_returns_unhealthy_for_server_error(monkeypatch):
    def mock_get(*args, **kwargs):
        return httpx.Response(503, request=httpx.Request("GET", args[0]))

    monkeypatch.setattr(httpx, "get", mock_get)

    result = check_endpoint("http://host.docker.internal:8001/health")

    assert result["status"] == "unhealthy"
    assert result["http_status_code"] == 503


def test_check_endpoint_handles_timeout(monkeypatch):
    def mock_get(*args, **kwargs):
        raise httpx.TimeoutException("Request timed out")

    monkeypatch.setattr(httpx, "get", mock_get)

    result = check_endpoint("http://host.docker.internal:8001/health")

    assert result["status"] == "unhealthy"
    assert result["http_status_code"] is None
    assert result["error_message"] == "Health check timed out"


def test_check_endpoint_handles_connection_error(monkeypatch):
    def mock_get(*args, **kwargs):
        raise httpx.ConnectError("Connection failed")

    monkeypatch.setattr(httpx, "get", mock_get)

    result = check_endpoint("http://host.docker.internal:8001/health")

    assert result["status"] == "unhealthy"
    assert result["http_status_code"] is None
    assert "ConnectError" in result["error_message"]


def test_rejects_unapproved_url_without_http_request(monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("HTTP request must not be made")

    monkeypatch.setattr(
        "app.services.health.httpx.get",
        unexpected_request,
    )

    result = check_endpoint("http://127.0.0.1:8001/health")

    assert result["status"] == "unhealthy"
    assert result["http_status_code"] is None
    assert result["latency_ms"] == 0.0
    assert result["error_message"] == "Health check URL is not permitted"
