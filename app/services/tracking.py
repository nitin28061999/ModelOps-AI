import mlflow
from app.config import Settings

def log_registration(model_data: dict) -> str:
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("modelops-model-registry")
    with mlflow.start_run(run_name=f"register-{model_data['name']}-{model_data['version']}") as run:
        mlflow.set_tags({
            "model.name": model_data["name"],
            "model.version": model_data["version"],
            "model.framework": model_data["framework"],
            "model.task_type": model_data["task_type"],
            "model.source_repository": model_data.get("source_repository") or "",
        })
        mlflow.log_params({
            "framework": model_data["framework"],
            "task_type": model_data["task_type"],
            "version": model_data["version"],
        })
        return run.info.run_id
