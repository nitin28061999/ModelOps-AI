
import json
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.db.models import ModelInferenceEvent
from app.services.inference import record_inference_event

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}

MODEL_PAYLOAD = {
    "name": "inference-test-model",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "regression",
    "input_schema": {},
    "metadata_json": {},
}

EVENT_PAYLOAD = {
    "latency_ms": 42.7,
    "status": "success",
    "http_status_code": 200,
    "error_type": None,
}


def create_model(client):
    response = client.post(
        "/api/v1/models",
        json=MODEL_PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    return UUID(response.json()["id"])


def test_create_inference_event(client, test_db):
    model_id = create_model(client)

    response = client.post(
        f"/api/v1/models/{model_id}/inference-events",
        json=EVENT_PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201

    result = response.json()

    assert result["model_id"] == str(model_id)
    assert result["latency_ms"] == 42.7
    assert result["status"] == "success"
    assert result["http_status_code"] == 200
    assert result["error_type"] is None
    assert result["recorded_at"] is not None

    event = test_db.scalar(
        select(ModelInferenceEvent).where(
            ModelInferenceEvent.id == UUID(result["id"])
        )
    )

    assert event is not None
    assert event.model_id == model_id


def test_create_error_inference_event(client):
    model_id = create_model(client)

    payload = {
        "latency_ms": 125.5,
        "status": "error",
        "http_status_code": 500,
        "error_type": "PredictionError",
    }

    response = client.post(
        f"/api/v1/models/{model_id}/inference-events",
        json=payload,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    assert response.json()["status"] == "error"
    assert response.json()["error_type"] == "PredictionError"


def test_inference_event_returns_404_for_unknown_model(client):
    response = client.post(
        f"/api/v1/models/{uuid4()}/inference-events",
        json=EVENT_PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_inference_event_requires_api_key(client):
    model_id = create_model(client)

    response = client.post(
        f"/api/v1/models/{model_id}/inference-events",
        json=EVENT_PAYLOAD,
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "payload",
    [
        {**EVENT_PAYLOAD, "latency_ms": -1},
        {**EVENT_PAYLOAD, "latency_ms": float("nan")},
        {**EVENT_PAYLOAD, "latency_ms": float("inf")},
        {**EVENT_PAYLOAD, "status": "pending"},
        {**EVENT_PAYLOAD, "http_status_code": 99},
        {**EVENT_PAYLOAD, "http_status_code": 600},
        {**EVENT_PAYLOAD, "error_type": "Invalid error message!"},
        {**EVENT_PAYLOAD, "unexpected_field": "not allowed"},
    ],
)
def test_inference_event_rejects_invalid_payload(client, payload):
    model_id = create_model(client)

    response = client.post(
        f"/api/v1/models/{model_id}/inference-events",
        content=json.dumps(payload, allow_nan=True),
        headers={
            **AUTH_HEADERS,
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422


def test_inference_event_rolls_back_on_database_error():
    model_id = uuid4()
    db = MagicMock()
    db.add.side_effect = SQLAlchemyError("Database unavailable")

    with patch(
        "app.services.inference.get_model",
        return_value=MagicMock(),
    ):
        with pytest.raises(SQLAlchemyError):
            record_inference_event(
                db,
                model_id,
                EVENT_PAYLOAD,
            )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()
