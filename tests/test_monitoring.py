from datetime import UTC, datetime
from uuid import UUID, uuid4

from app.db.models import ModelHealthCheck

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}


PAYLOAD = {
    "name": "monitoring-test-model",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "regression",
    "health_check_url": "http://host.docker.internal:8001/health",
    "input_schema": {},
    "metadata_json": {},
}


def create_model(client, payload=None):
    response = client.post(
        "/api/v1/models",
        json=payload or PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    return UUID(response.json()["id"])


def add_health_check(
    test_db,
    model_id,
    health_status="healthy",
    latency_ms=12.5,
    checked_at=None,
):
    record = ModelHealthCheck(
        model_id=model_id,
        status=health_status,
        http_status_code=(
            200 if health_status == "healthy" else 503
        ),
        latency_ms=latency_ms,
        error_message=(
            None if health_status == "healthy"
            else "Health endpoint unavailable"
        ),
    )
    if checked_at is not None:
        record.checked_at = checked_at

    test_db.add(record)
    test_db.commit()
    test_db.refresh(record)

    return record


def test_latest_health_check(client, test_db):
    model_id = create_model(client)
    add_health_check(test_db, model_id)

    response = client.get(
        f"/api/v1/models/{model_id}/health",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["latency_ms"] == 12.5


def test_latest_health_returns_null_when_no_checks(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/health",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json() is None



def test_health_history_returns_recent_checks(client, test_db):
    model_id = create_model(client)

    add_health_check(
        test_db,
        model_id,
        "healthy",
        10.0,
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    newer_check = add_health_check(
        test_db,
        model_id,
        "unhealthy",
        20.0,
        checked_at=datetime(2026, 1, 2, tzinfo=UTC),
    )

    response = client.get(
        f"/api/v1/models/{model_id}/health/history?limit=1",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    history = response.json()

    assert len(history) == 1
    assert history[0]["id"] == str(newer_check.id)
    assert history[0]["status"] == "unhealthy"
    assert history[0]["latency_ms"] == 20.0



def test_health_history_rejects_invalid_limit(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/health/history?limit=101",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_health_endpoints_return_404_for_unknown_model(client):
    model_id = uuid4()

    response = client.get(
        f"/api/v1/models/{model_id}/health",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404

    response = client.get(
        f"/api/v1/models/{model_id}/health/history",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_health_endpoints_require_api_key(client):
    model_id = uuid4()

    response = client.get(
        f"/api/v1/models/{model_id}/health"
    )

    assert response.status_code == 401

    response = client.get("/api/v1/health/summary")

    assert response.status_code == 401


def test_health_summary(client, test_db):
    monitored_id = create_model(client)

    unconfigured_id = create_model(
        client,
        {
            **PAYLOAD,
            "name": "unconfigured-test-model",
            "health_check_url": None,
        },
    )

    create_model(
        client,
        {
            **PAYLOAD,
            "name": "unknown-test-model",
        },
    )

    add_health_check(
        test_db,
        monitored_id,
        "unhealthy",
        checked_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    add_health_check(
        test_db,
        monitored_id,
        "healthy",
        checked_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    add_health_check(
        test_db,
        unconfigured_id,
        "unhealthy",
        checked_at=datetime(2026, 1, 3, tzinfo=UTC),
    )

    response = client.get(
        "/api/v1/health/summary",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    summary = response.json()

    assert summary["total_models"] == 3
    assert summary["configured_models"] == 2
    assert summary["unconfigured_models"] == 1
    assert summary["healthy_models"] == 1
    assert summary["unhealthy_models"] == 0
    assert summary["unknown_models"] == 1
