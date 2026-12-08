import uuid

import app.api.routes as routes  # noqa: PLR0402
from app.services import registry

PAYLOAD = {
    "name": "smartdemand-xgboost",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "time_series_regression",
    "source_repository": "https://github.com/nitin28061999/SmartDemand-AI",
    "inference_url": "http://localhost:8001/forecast",
    "artifact_uri": "models/xgboost_final_model.joblib",
    "input_schema": {"required": ["store", "item", "horizon_days"]},
    "metadata_json": {"forecasting_strategy": "recursive"},
}

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}
def test_register_smartdemand_model(client):
    response = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["name"] == "smartdemand-xgboost"
    assert data["framework"] == "xgboost"
    assert data["tracking_status"] == "tracked"
    assert data["mlflow_run_id"] == "test-run-123"
def test_list_registered_models(client):
    client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )
    response = client.get(
        "/api/v1/models",
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 200
    assert len(response.json()) == 1

def test_duplicate_name_version_returns_conflict(client):
    client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )
    response = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 409

def test_invalid_model_name_rejected(client):
    invalid = {**PAYLOAD, "name": "not a valid name"}
    response = client.post(
        "/api/v1/models",
        json=invalid,
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 422

def test_model_not_found(client):
    response = client.get(
        f"/api/v1/models/{uuid.uuid4()}",
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 404

def test_missing_api_key_rejected(client):
    response = client.get("/api/v1/models")
    assert response.status_code == 401

def test_invalid_api_key_rejected(client):
    response = client.get(
        "/api/v1/models",
        headers={"X-API-Key": "incorrect-key"},
    )
    assert response.status_code == 401

def test_tracking_retry_success(client, monkeypatch):
    def fail_tracking(payload, registration_id):
        raise RuntimeError("MLflow unavailable")

    monkeypatch.setattr(registry, "log_registration", fail_tracking)

    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert created.status_code == 201
    model_id = created.json()["id"]
    assert created.json()["tracking_status"] == "failed"

    calls = []

    def succeed_tracking(payload, registration_id):
        calls.append(registration_id)
        return "recovered-run-123"

    monkeypatch.setattr(registry, "log_registration", succeed_tracking)

    response = client.post(
        f"/api/v1/models/{model_id}/tracking/retry",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["tracking_status"] == "tracked"
    assert response.json()["mlflow_run_id"] == "recovered-run-123"
    assert calls == [model_id]


def test_tracking_retry_failure_keeps_failed_status(client, monkeypatch):
    def fail_tracking(payload, registration_id):
        raise RuntimeError("MLflow unavailable")

    monkeypatch.setattr(registry, "log_registration", fail_tracking)

    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    model_id = created.json()["id"]

    response = client.post(
        f"/api/v1/models/{model_id}/tracking/retry",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["tracking_status"] == "failed"


def test_tracking_retry_already_tracked_does_not_call_mlflow(
    client,
    monkeypatch,
):  # sourcery skip: simplify-empty-collection-comparison
    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    model_id = created.json()["id"]
    assert created.json()["tracking_status"] == "tracked"

    calls = []

    def unexpected_tracking_call(payload, registration_id):
        calls.append(registration_id)
        raise AssertionError("MLflow should not be called")

    monkeypatch.setattr(
        registry,
        "log_registration",
        unexpected_tracking_call,
    )

    response = client.post(
        f"/api/v1/models/{model_id}/tracking/retry",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["tracking_status"] == "tracked"
    assert calls == []


def test_tracking_retry_pending_status_returns_conflict(
    client,
    monkeypatch,
):
    def reject_pending_retry(db, model_id):
        raise registry.TrackingRetryNotAllowedError(
            "Only failed registrations can be retried."
        )

    monkeypatch.setattr(routes, "retry_tracking", reject_pending_retry)

    response = client.post(
        f"/api/v1/models/{uuid.uuid4()}/tracking/retry",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 409


def test_tracking_retry_model_not_found(client):
    response = client.post(
        f"/api/v1/models/{uuid.uuid4()}/tracking/retry",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_tracking_retry_requires_api_key(client):
    response = client.post(
        f"/api/v1/models/{uuid.uuid4()}/tracking/retry",
    )

    assert response.status_code == 401

def test_retry_tracking_rejects_pending_model(client, test_db):
    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert created.status_code == 201

    model_id = uuid.UUID(created.json()["id"])
    record = registry.get_model(test_db, model_id)

    assert record is not None

    record.tracking_status = "pending"
    test_db.commit()

    try:
        registry.retry_tracking(test_db, model_id)
        raise AssertionError("Expected retry to be rejected")
    except registry.TrackingRetryNotAllowedError:
        pass

    test_db.refresh(record)
    assert record.tracking_status == "pending"

def test_update_model_health_check_url(client):
    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert created.status_code == 201
    model_id = created.json()["id"]

    health_url = "http://host.docker.internal:8001/health"

    response = client.patch(
        f"/api/v1/models/{model_id}/health-check",
        json={"health_check_url": health_url},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["health_check_url"] == health_url


def test_clear_model_health_check_url(client):
    created = client.post(
        "/api/v1/models",
        json={
            **PAYLOAD,
            "health_check_url": "http://host.docker.internal:8001/health",
        },
        headers=AUTH_HEADERS,
    )

    model_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/models/{model_id}/health-check",
        json={"health_check_url": None},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["health_check_url"] is None


def test_update_health_check_model_not_found(client):
    response = client.patch(
        f"/api/v1/models/{uuid.uuid4()}/health-check",
        json={
            "health_check_url": "http://host.docker.internal:8001/health"
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_update_health_check_invalid_url(client):
    created = client.post(
        "/api/v1/models",
        json=PAYLOAD,
        headers=AUTH_HEADERS,
    )

    model_id = created.json()["id"]

    response = client.patch(
        f"/api/v1/models/{model_id}/health-check",
        json={"health_check_url": "not-a-valid-url"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_update_health_check_requires_api_key(client):
    response = client.patch(
        f"/api/v1/models/{uuid.uuid4()}/health-check",
        json={
            "health_check_url": "http://host.docker.internal:8001/health"
        },
    )

    assert response.status_code == 401
