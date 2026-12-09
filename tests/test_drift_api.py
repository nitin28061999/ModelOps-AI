
from uuid import UUID, uuid4

import pytest

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}

MODEL_PAYLOAD = {
    "name": "drift-test-model",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "regression",
    "input_schema": {},
    "metadata_json": {},
}

PROFILE_PAYLOAD = {
    "feature_profiles": {
        "age": {
            "bin_edges": [0.0, 30.0, 60.0],
            "counts": [50, 50],
        },
        "income": {
            "bin_edges": [0.0, 50000.0, 100000.0],
            "counts": [40, 60],
        },
    },
    "warning_threshold": 0.10,
    "critical_threshold": 0.20,
}

CURRENT_DISTRIBUTIONS = {
    "age": [50, 50],
    "income": [40, 60],
}


def create_model(client):
    response = client.post(
        "/api/v1/models",
        json=MODEL_PAYLOAD,
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    return UUID(response.json()["id"])


def configure_profile(client, model_id, payload=None):
    return client.put(
        f"/api/v1/models/{model_id}/drift/profile",
        json=payload or PROFILE_PAYLOAD,
        headers=AUTH_HEADERS,
    )


def test_configure_drift_profile(client):
    model_id = create_model(client)

    response = configure_profile(client, model_id)

    assert response.status_code == 200

    data = response.json()
    assert data["model_id"] == str(model_id)
    assert data["feature_profiles"]["age"]["counts"] == [50, 50]
    assert data["warning_threshold"] == 0.10
    assert data["critical_threshold"] == 0.20
    assert data["created_at"] is not None
    assert data["updated_at"] is not None


def test_configure_drift_profile_updates_existing_profile(client):
    model_id = create_model(client)

    first = configure_profile(client, model_id)
    assert first.status_code == 200

    updated_payload = {
        **PROFILE_PAYLOAD,
        "warning_threshold": 0.15,
        "critical_threshold": 0.25,
    }

    second = configure_profile(client, model_id, updated_payload)

    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["warning_threshold"] == 0.15
    assert second.json()["critical_threshold"] == 0.25


def test_evaluate_drift(client):
    model_id = create_model(client)

    profile_response = configure_profile(client, model_id)
    assert profile_response.status_code == 200

    response = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={"current_distributions": CURRENT_DISTRIBUTIONS},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201

    data = response.json()
    assert data["model_id"] == str(model_id)
    assert data["status"] == "stable"
    assert data["sample_size"] == 100
    assert "age" in data["feature_scores"]
    assert "income" in data["feature_scores"]
    assert data["evaluated_at"] is not None


def test_drift_evaluation_requires_reference_profile(client):
    model_id = create_model(client)

    response = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={"current_distributions": CURRENT_DISTRIBUTIONS},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 409


def test_drift_evaluation_rejects_unknown_feature(client):
    model_id = create_model(client)
    configure_profile(client, model_id)

    response = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={
            "current_distributions": {
                "age": [50, 50],
                "unknown_feature": [50, 50],
            }
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_drift_evaluation_rejects_small_sample(client):
    model_id = create_model(client)
    configure_profile(client, model_id)

    response = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={
            "current_distributions": {
                "age": [10, 10],
                "income": [10, 10],
            }
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {
            **PROFILE_PAYLOAD,
            "warning_threshold": 0.20,
            "critical_threshold": 0.10,
        },
        {
            "feature_profiles": {
                "age": {
                    "bin_edges": [0.0, 30.0, 30.0],
                    "counts": [50, 50],
                }
            },
            "warning_threshold": 0.10,
            "critical_threshold": 0.20,
        },
        {
            "feature_profiles": {
                "age": {
                    "bin_edges": [0.0, 30.0, 60.0],
                    "counts": [50],
                }
            },
            "warning_threshold": 0.10,
            "critical_threshold": 0.20,
        },
        {
            **PROFILE_PAYLOAD,
            "unexpected_field": "not allowed",
        },
    ],
)
def test_configure_drift_profile_rejects_invalid_payload(client, payload):
    model_id = create_model(client)

    response = configure_profile(client, model_id, payload)

    assert response.status_code == 422


def test_drift_profile_returns_404_for_unknown_model(client):
    response = configure_profile(client, uuid4())

    assert response.status_code == 404


def test_drift_evaluation_returns_404_for_unknown_model(client):
    response = client.post(
        f"/api/v1/models/{uuid4()}/drift/evaluate",
        json={"current_distributions": CURRENT_DISTRIBUTIONS},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_drift_reports_returns_empty_list_when_no_reports(client):
    model_id = create_model(client)
    configure_profile(client, model_id)

    response = client.get(
        f"/api/v1/models/{model_id}/drift/reports",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json() == []


def test_drift_reports_returns_evaluation_history(client):
    model_id = create_model(client)
    configure_profile(client, model_id)

    evaluation_url = f"/api/v1/models/{model_id}/drift/evaluate"

    for _ in range(2):
        result = client.post(
            evaluation_url,
            json={"current_distributions": CURRENT_DISTRIBUTIONS},
            headers=AUTH_HEADERS,
        )
        assert result.status_code == 201

    response = client.get(
        f"/api/v1/models/{model_id}/drift/reports",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_drift_reports_respects_limit(client):
    model_id = create_model(client)
    configure_profile(client, model_id)

    evaluation_url = f"/api/v1/models/{model_id}/drift/evaluate"

    for _ in range(2):
        client.post(
            evaluation_url,
            json={"current_distributions": CURRENT_DISTRIBUTIONS},
            headers=AUTH_HEADERS,
        )

    response = client.get(
        f"/api/v1/models/{model_id}/drift/reports?limit=1",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_drift_reports_rejects_invalid_limit(client):
    model_id = create_model(client)

    response = client.get(
        f"/api/v1/models/{model_id}/drift/reports?limit=0",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "method,path",
    [
        ("put", "/api/v1/models/{model_id}/drift/profile"),
        ("post", "/api/v1/models/{model_id}/drift/evaluate"),
        ("get", "/api/v1/models/{model_id}/drift/reports"),
    ],
)
def test_drift_endpoints_require_api_key(client, method, path):
    model_id = create_model(client)
    url = path.format(model_id=model_id)

    response = getattr(client, method)(url)

    assert response.status_code == 401
