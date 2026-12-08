import os

import httpx

BASE_URL = os.getenv("MODELOPS_API_URL", "http://localhost:8010")
SMARTDEMAND_URL = os.getenv("SMARTDEMAND_API_URL", "http://localhost:8001")
MODELOPS_API_KEY = os.getenv("MODELOPS_API_KEY", "")

payload = {
    "name": "smartdemand-xgboost",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "time_series_regression",
    "source_repository": "https://github.com/nitin28061999/SmartDemand-AI",
    "inference_url": f"{SMARTDEMAND_URL.rstrip('/')}/forecast",
    "health_check_url": os.getenv(
        "SMARTDEMAND_HEALTH_URL",
        "http://host.docker.internal:8001/health",
    ),
    "artifact_uri": "models/xgboost_final_model.joblib",
    "input_schema": {
        "type": "object",
        "required": ["store", "item", "horizon_days"],
        "properties": {
            "store": {"type": "integer", "minimum": 1, "maximum": 10},
            "item": {"type": "integer", "minimum": 1, "maximum": 50},
            "horizon_days": {"type": "integer", "minimum": 1, "maximum": 90, "default": 7}
        }
    },
    "metadata_json": {
        "model_family": "XGBoost",
        "forecasting_strategy": "recursive",
        "serving_history": "data/serving/history.csv",
        "initial_integration": True,
        "notes": "External model registration; model binary remains in SmartDemand artifact storage."
    }
}

if not MODELOPS_API_KEY:
    raise RuntimeError("MODELOPS_API_KEY is not configured")

response = httpx.post(
    f"{BASE_URL}/api/v1/models",
    json=payload,
    headers={"X-API-Key": MODELOPS_API_KEY},
    timeout=20,
)
response.raise_for_status()
print(response.status_code)
print(response.json())
