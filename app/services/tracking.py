
from mlflow.tracking import MlflowClient

from app.config import Settings

EXPERIMENT_NAME = "modelops-model-registry"
REGISTRATION_ID_TAG = "modelops.registration_id"


def log_registration(
    model_data: dict,
    registration_id: str,
) -> str:
    """Create or recover the MLflow run for a model registration."""

    settings = Settings()
    client = MlflowClient(
        tracking_uri=settings.mlflow_tracking_uri,
    )

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id

    existing_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.`{REGISTRATION_ID_TAG}` = '{registration_id}'"
        ),
        max_results=100,
        order_by=["attributes.start_time DESC"],
    )

    finished_run = next(
        (run for run in existing_runs if run.info.status == "FINISHED"),
        None,
    )

    if finished_run is not None:
        return finished_run.info.run_id

    running_run = next(
        (run for run in existing_runs if run.info.status == "RUNNING"),
        None,
    )

    if running_run is not None:
        run = running_run
    else:
        run = client.create_run(
            experiment_id=experiment_id,
            tags={
                REGISTRATION_ID_TAG: registration_id,
                "model.name": model_data["name"],
                "model.version": model_data["version"],
                "model.framework": model_data["framework"],
                "model.task_type": model_data["task_type"],
                "model.source_repository": (
                    model_data.get("source_repository") or ""
                ),
            },
            run_name=(
                f"register-{model_data['name']}-{model_data['version']}"
            ),
        )

    run_id = run.info.run_id

    client.log_params(
        run_id,
        {
            "framework": model_data["framework"],
            "task_type": model_data["task_type"],
            "version": model_data["version"],
        },
    )

    client.set_terminated(run_id, status="FINISHED")

    return run_id
