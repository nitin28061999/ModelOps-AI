from app.db.session import SessionLocal
from app.db.models import RegisteredModel
from app.services.tracking import log_registration

db = SessionLocal()

try:
    record = (
        db.query(RegisteredModel)
        .filter(
            RegisteredModel.name == "smartdemand-xgboost",
            RegisteredModel.version == "1.0.0",
        )
        .one_or_none()
    )

    if record is None:
        raise RuntimeError("Existing model registration was not found.")

    if record.tracking_status == "tracked" and record.mlflow_run_id:
        print("Already tracked. No changes made.")
        print("MLflow run ID:", record.mlflow_run_id)
    else:
        payload = {
            "name": record.name,
            "version": record.version,
            "framework": record.framework,
            "task_type": record.task_type,
            "source_repository": record.source_repository,
            "inference_url": record.inference_url,
            "artifact_uri": record.artifact_uri,
        }

        print("Creating MLflow tracking run...")
        run_id = log_registration(payload)

        record.mlflow_run_id = run_id
        record.tracking_status = "tracked"
        db.commit()

        print("Recovery successful.")
        print("Model:", record.name)
        print("Version:", record.version)
        print("Tracking status:", record.tracking_status)
        print("MLflow run ID:", record.mlflow_run_id)

except Exception:
    db.rollback()
    raise

finally:
    db.close()
