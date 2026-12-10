from uuid import UUID, uuid4

AUTH_HEADERS = {"X-API-Key": "test-modelops-key"}

MODEL_PAYLOAD = {
    "name": "alert-api-model",
    "version": "1.0",
    "framework": "scikit-learn",
    "task_type": "classification",
    "input_schema": {},
    "metadata_json": {},
}


def create_model(client) -> UUID:
    response = client.post(
        "/api/v1/models",
        json=MODEL_PAYLOAD,
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 201
    return UUID(response.json()["id"])


def create_drift_warning(client, model_id, create_rule=True):
    profile = {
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
        "critical_threshold": 0.30,
    }
    configured = client.put(
        f"/api/v1/models/{model_id}/drift/profile",
        json=profile,
        headers=AUTH_HEADERS,
    )
    assert configured.status_code == 200
    if create_rule:
        rule = client.post(
            "/api/v1/alert-rules",
            json={
                "model_id": str(model_id),
                "condition": "drift_warning",
                "severity": "warning",
            },
            headers=AUTH_HEADERS,
        )
        assert rule.status_code == 201
    evaluation = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={
            "current_distributions": {
                "age": [76, 24],
                "income": [40, 60],
            }
        },
        headers=AUTH_HEADERS,
    )
    assert evaluation.status_code == 201
    assert evaluation.json()["status"] == "warning"
    alerts = client.get(
        "/api/v1/alerts",
        params={"model_id": str(model_id)},
        headers=AUTH_HEADERS,
    )
    assert alerts.status_code == 200
    active_alerts = [
        item
        for item in alerts.json()
        if item["status"] in ("open", "acknowledged")
    ]
    assert len(active_alerts) == 1
    return active_alerts[0]


def test_create_and_list_model_alert_rules(client):
    model_id = create_model(client)
    payload = {
        "model_id": str(model_id),
        "condition": "health_unhealthy",
        "severity": "critical",
    }

    created = client.post(
        "/api/v1/alert-rules",
        json=payload,
        headers=AUTH_HEADERS,
    )

    assert created.status_code == 201
    assert created.json()["model_id"] == str(model_id)
    assert created.json()["condition"] == "health_unhealthy"
    assert created.json()["enabled"] is True

    all_rules = client.get(
        "/api/v1/alert-rules",
        headers=AUTH_HEADERS,
    )
    filtered_rules = client.get(
        "/api/v1/alert-rules",
        params={"model_id": str(model_id)},
        headers=AUTH_HEADERS,
    )

    assert all_rules.status_code == 200
    assert filtered_rules.status_code == 200
    assert len(all_rules.json()) == 1
    assert len(filtered_rules.json()) == 1
    assert filtered_rules.json()[0]["id"] == created.json()["id"]


def test_alert_rule_endpoints_reject_unknown_models(client):
    payload = {
        "model_id": str(uuid4()),
        "condition": "health_unhealthy",
        "severity": "critical",
    }

    created = client.post(
        "/api/v1/alert-rules",
        json=payload,
        headers=AUTH_HEADERS,
    )
    listed = client.get(
        "/api/v1/alert-rules",
        params={"model_id": payload["model_id"]},
        headers=AUTH_HEADERS,
    )

    assert created.status_code == 404
    assert listed.status_code == 404


def test_creating_duplicate_alert_rule_returns_conflict(client):
    model_id = create_model(client)
    payload = {
        "model_id": str(model_id),
        "condition": "health_unhealthy",
        "severity": "critical",
    }

    first = client.post(
        "/api/v1/alert-rules",
        json=payload,
        headers=AUTH_HEADERS,
    )
    duplicate = client.post(
        "/api/v1/alert-rules",
        json=payload,
        headers=AUTH_HEADERS,
    )

    assert first.status_code == 201
    assert duplicate.status_code == 409


def test_drift_alert_incident_lifecycle(client):
    model_id = create_model(client)
    alert = create_drift_warning(client, model_id)
    alert_id = alert["id"]

    assert alert["condition"] == "drift_warning"
    assert alert["severity"] == "warning"
    assert alert["status"] == "open"
    assert alert["source_drift_report_id"] is not None

    filtered = client.get(
        "/api/v1/alerts",
        params={
            "model_id": str(model_id),
            "status": "open",
            "severity": "warning",
        },
        headers=AUTH_HEADERS,
    )
    assert filtered.status_code == 200
    assert len(filtered.json()) == 1

    retrieved = client.get(
        f"/api/v1/alerts/{alert_id}",
        headers=AUTH_HEADERS,
    )
    assert retrieved.status_code == 200
    assert retrieved.json() == alert

    acknowledged = client.post(
        f"/api/v1/alerts/{alert_id}/acknowledge",
        headers=AUTH_HEADERS,
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"
    assert acknowledged.json()["acknowledged_at"] is not None

    recovered = client.post(
        f"/api/v1/models/{model_id}/drift/evaluate",
        json={
            "current_distributions": {
                "age": [50, 50],
                "income": [40, 60],
            }
        },
        headers=AUTH_HEADERS,
    )
    assert recovered.status_code == 201
    assert recovered.json()["status"] == "stable"

    automatically_resolved = client.get(
        f"/api/v1/alerts/{alert_id}",
        headers=AUTH_HEADERS,
    )
    assert automatically_resolved.status_code == 200
    assert automatically_resolved.json()["status"] == "resolved"
    assert automatically_resolved.json()["resolved_at"] is not None

    second_alert = create_drift_warning(
        client,
        model_id,
        create_rule=False,
    )
    assert second_alert["status"] == "open"

    open_alerts = client.get(
        "/api/v1/alerts",
        params={
            "model_id": str(model_id),
            "status": "open",
        },
        headers=AUTH_HEADERS,
    )
    assert open_alerts.status_code == 200
    assert len(open_alerts.json()) == 1
    manual_alert_id = open_alerts.json()[0]["id"]

    manually_resolved = client.post(
        f"/api/v1/alerts/{manual_alert_id}/resolve",
        headers=AUTH_HEADERS,
    )
    assert manually_resolved.status_code == 200
    assert manually_resolved.json()["status"] == "resolved"
    assert manually_resolved.json()["resolved_at"] is not None


def test_update_alert_rule(client):
    model_id = create_model(client)
    payload = {
        "model_id": str(model_id),
        "condition": "health_unhealthy",
        "severity": "warning",
    }
    created = client.post(
        "/api/v1/alert-rules",
        json=payload,
        headers=AUTH_HEADERS,
    )
    assert created.status_code == 201
    rule_id = created.json()["id"]

    updated = client.patch(
        f"/api/v1/alert-rules/{rule_id}",
        json={"severity": "critical", "enabled": False},
        headers=AUTH_HEADERS,
    )
    assert updated.status_code == 200
    assert updated.json()["severity"] == "critical"
    assert updated.json()["enabled"] is False

    missing = client.patch(
        f"/api/v1/alert-rules/{uuid4()}",
        json={"enabled": False},
        headers=AUTH_HEADERS,
    )
    assert missing.status_code == 404


def test_alert_endpoints_require_api_key(client):
    model_id = create_model(client)
    response = client.get(
        "/api/v1/alerts",
        params={"model_id": str(model_id)},
    )
    assert response.status_code == 401

    response = client.get("/api/v1/alert-rules")
    assert response.status_code == 401
