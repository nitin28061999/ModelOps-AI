import os
import httpx

BASE_URL = os.getenv("MODELOPS_API_URL", "http://localhost:8000")
SMARTDEMAND_URL = os.getenv("SMARTDEMAND_API_URL", "http://localhost:8001")

payload = {
    "name": "smartdemand-xgboost",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "time_series_regression",
    "source_repository": "https://github.com/nitin28061999/SmartDemand-AI",
    "inference_url": f"{SMARTDEMAND_URL.rstrip('/')}/forecast",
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

response = httpx.post(f"{BASE_URL}/api/v1/models", json=payload, timeout=20)
response.raise_for_status()
print(response.status_code)
print(response.json())
