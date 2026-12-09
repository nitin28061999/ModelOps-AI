
from datetime import datetime, timedelta, timezone
from uuid import UUID

from app.db.models import ModelInferenceEvent

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}

MODEL_PAYLOAD = {
    "name": "analytics-test-model",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "regression",
    "input_schema": {},
    "metadata_json": {},
}


def create_model(client):
    response = client.post(
        "/api/v1/models",
        json=MODEL_PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    return UUID(response.json()["id"])


def add_event(
    db,
    model_id,
    latency_ms,
    event_status,
    recorded_at,
):
    event = ModelInferenceEvent(
        model_id=model_id,
        latency_ms=latency_ms,
        status=event_status,
        http_status_code=200 if event_status == "success" else 500,
        error_type=None if event_status == "success" else "PredictionError",
        recorded_at=recorded_at,
    )

    db.add(event)
    db.commit()


def test_inference_summary_returns_correct_metrics(client, test_db):
    model_id = create_model(client)
    now = datetime.now(timezone.utc)

    events = [
        (10.0, "success"),
        (20.0, "success"),
        (30.0, "error"),
        (40.0, "success"),
        (50.0, "success"),
    ]

    for latency, event_status in events:
        add_event(test_db, model_id, latency, event_status, now)

    response = client.get(
        f"/api/v1/models/{model_id}/inference/summary",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["window"] == "24h"
    assert result["total_requests"] == 5
    assert result["successful_requests"] == 4
    assert result["failed_requests"] == 1
    assert result["success_rate"] == 80.0
    assert result["average_latency_ms"] == 30.0
    assert result["p95_latency_ms"] == 48.0
    assert result["min_latency_ms"] == 10.0
    assert result["max_latency_ms"] == 50.0


def test_inference_summary_handles_empty_events(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/inference/summary",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0
    assert result["success_rate"] == 0.0
    assert result["average_latency_ms"] is None
    assert result["p95_latency_ms"] is None
    assert result["min_latency_ms"] is None
    assert result["max_latency_ms"] is None


def test_inference_summary_filters_by_time_window(client, test_db):
    model_id = create_model(client)
    now = datetime.now(timezone.utc)

    add_event(
        test_db,
        model_id,
        25.0,
        "success",
        now - timedelta(hours=1),
    )

    add_event(
        test_db,
        model_id,
        100.0,
        "error",
        now - timedelta(days=2),
    )

    response = client.get(
        f"/api/v1/models/{model_id}/inference/summary?window=24h",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_requests"] == 1
    assert result["successful_requests"] == 1
    assert result["failed_requests"] == 0


def test_inference_summary_returns_404_for_unknown_model(client):
    response = client.get(
        f"/api/v1/models/{UUID(int=0)}/inference/summary",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_inference_summary_requires_api_key(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/inference/summary",
    )

    assert response.status_code == 401


def test_inference_summary_rejects_invalid_window(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/inference/summary?window=90d",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_inference_trends_groups_events_by_hour(client, test_db):
    model_id = create_model(client)

    now = datetime.now(timezone.utc)
    base = now.replace(
        minute=30,
        second=0,
        microsecond=0,
    )

    if base > now:
        base -= timedelta(hours=1)

    add_event(
        test_db,
        model_id,
        20.0,
        "success",
        base - timedelta(minutes=5),
    )

    add_event(
        test_db,
        model_id,
        40.0,
        "error",
        base - timedelta(minutes=10),
    )

    add_event(
        test_db,
        model_id,
        60.0,
        "success",
        base - timedelta(hours=2, minutes=5),
    )

    response = client.get(
        f"/api/v1/models/{model_id}/inference/trends?window=24h",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200

    trends = response.json()

    assert len(trends) == 2
    assert sum(item["total_requests"] for item in trends) == 3
    assert sum(item["successful_requests"] for item in trends) == 2
    assert sum(item["failed_requests"] for item in trends) == 1

    recent_bucket = next(
        item for item in trends
        if item["total_requests"] == 2
    )

    assert recent_bucket["average_latency_ms"] == 30.0
    assert recent_bucket["error_rate"] == 50.0


def test_inference_trends_returns_empty_list_without_events(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/inference/trends",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json() == []
