
import httpx
import pytest

from dashboard.api_client import APIError, ModelOpsAPIClient


def make_client(monkeypatch, handler, api_key="test-dashboard-key"):
    real_client = httpx.Client
    transport = httpx.MockTransport(handler)

    monkeypatch.setattr(
        "dashboard.api_client.httpx.Client",
        lambda **kwargs: real_client(
            transport=transport,
            **kwargs,
        ),
    )

    return ModelOpsAPIClient(
        base_url="http://localhost:8010/",
        api_key=api_key,
    )


def test_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("MODELOPS_API_KEY", raising=False)

    with pytest.raises(
        ValueError,
        match="MODELOPS_API_KEY environment variable is required",
    ):
        ModelOpsAPIClient(api_key="")


def test_client_sends_authentication_header_and_returns_json(monkeypatch):
    def handler(request):
        assert request.headers["X-API-Key"] == "test-dashboard-key"
        assert request.url == "http://localhost:8010/api/v1/models"

        return httpx.Response(
            200,
            json={"total_models": 2},
        )

    client = make_client(monkeypatch, handler)

    try:
        result = client.get("/api/v1/models")

        assert client.base_url == "http://localhost:8010"
        assert result == {"total_models": 2}
    finally:
        client.close()


def test_client_returns_none_for_no_content(monkeypatch):
    def handler(request):
        return httpx.Response(204)

    client = make_client(monkeypatch, handler)

    try:
        assert client.post("/api/v1/test") is None
    finally:
        client.close()


def test_client_raises_api_error_for_http_error(monkeypatch):
    def handler(request):
        return httpx.Response(
            401,
            json={"detail": "Invalid API key"},
        )

    client = make_client(monkeypatch, handler)

    try:
        with pytest.raises(APIError) as exc_info:
            client.get("/api/v1/models")

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid API key"
    finally:
        client.close()


def test_client_raises_api_error_for_invalid_json(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            text="not-json",
        )

    client = make_client(monkeypatch, handler)

    try:
        with pytest.raises(APIError) as exc_info:
            client.get("/api/v1/models")

        assert exc_info.value.status_code == 200
        assert exc_info.value.detail == (
            "ModelOps API returned an invalid JSON response"
        )
    finally:
        client.close()


def test_client_handles_timeout(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout(
            "Request timed out",
            request=request,
        )

    client = make_client(monkeypatch, handler)

    try:
        with pytest.raises(APIError) as exc_info:
            client.get("/api/v1/models")

        assert exc_info.value.status_code == 0
        assert exc_info.value.detail == "ModelOps API request timed out"
    finally:
        client.close()


def test_client_handles_connection_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    client = make_client(monkeypatch, handler)

    try:
        with pytest.raises(APIError) as exc_info:
            client.get("/api/v1/models")

        assert exc_info.value.status_code == 0
        assert exc_info.value.detail == "Could not connect to ModelOps API"
    finally:
        client.close()


@pytest.mark.parametrize(
    ("method_name", "expected_method"),
    [
        ("get", "GET"),
        ("post", "POST"),
        ("put", "PUT"),
        ("patch", "PATCH"),
        ("delete", "DELETE"),
    ],
)
def test_client_http_method_helpers(
    monkeypatch,
    method_name,
    expected_method,
):
    def handler(request):
        assert request.method == expected_method
        return httpx.Response(200, json={"method": expected_method})

    client = make_client(monkeypatch, handler)

    try:
        result = getattr(client, method_name)("/api/v1/test")
        assert result == {"method": expected_method}
    finally:
        client.close()
