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

def test_register_smartdemand_model(client):
    response = client.post("/api/v1/models", json=PAYLOAD)
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "smartdemand-xgboost"
    assert data["framework"] == "xgboost"
    assert data["tracking_status"] == "tracked"
    assert data["mlflow_run_id"] == "test-run-123"

def test_list_registered_models(client):
    client.post("/api/v1/models", json=PAYLOAD)
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    assert len(response.json()) == 1

def test_duplicate_name_version_returns_conflict(client):
    client.post("/api/v1/models", json=PAYLOAD)
    response = client.post("/api/v1/models", json=PAYLOAD)
    assert response.status_code == 409

def test_invalid_model_name_rejected(client):
    invalid = {**PAYLOAD, "name": "not a valid name"}
    response = client.post("/api/v1/models", json=invalid)
    assert response.status_code == 422

def test_model_not_found(client):
    import uuid
    response = client.get(f"/api/v1/models/{uuid.uuid4()}")
    assert response.status_code == 404
