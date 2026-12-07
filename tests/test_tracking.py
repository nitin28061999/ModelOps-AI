
from types import SimpleNamespace

from app.services import tracking

MODEL_DATA = {
    "name": "smartdemand-xgboost",
    "version": "1.0.0",
    "framework": "xgboost",
    "task_type": "time_series_regression",
    "source_repository": "https://github.com/nitin28061999/SmartDemand-AI",
}


class FakeMlflowClient:
    def __init__(self, tracking_uri=None):
        self.tracking_uri = tracking_uri
        self.created_runs = []
        self.logged_params = []
        self.terminated_runs = []
        self.existing_runs = []

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="2")

    def search_runs(self, **kwargs):
        return self.existing_runs

    def create_run(self, **kwargs):
        run = SimpleNamespace(
            info=SimpleNamespace(
                run_id="new-test-run",
                status="RUNNING",
            )
        )
        self.created_runs.append(kwargs)
        return run

    def log_params(self, run_id, params):
        self.logged_params.append((run_id, params))

    def set_terminated(self, run_id, status):
        self.terminated_runs.append((run_id, status))


def test_creates_and_finishes_new_run(monkeypatch):
    fake_client = FakeMlflowClient()

    monkeypatch.setattr(
        tracking,
        "MlflowClient",
        lambda tracking_uri=None: fake_client,
    )

    run_id = tracking.log_registration(
        MODEL_DATA,
        registration_id="registration-123",
    )

    assert run_id == "new-test-run"
    assert len(fake_client.created_runs) == 1
    assert fake_client.logged_params[0][0] == "new-test-run"
    assert fake_client.terminated_runs == [
        ("new-test-run", "FINISHED")
    ]

    tags = fake_client.created_runs[0]["tags"]
    assert tags[tracking.REGISTRATION_ID_TAG] == "registration-123"


def test_reuses_existing_finished_run(monkeypatch):
    fake_client = FakeMlflowClient()
    fake_client.existing_runs = [
        SimpleNamespace(
            info=SimpleNamespace(
                run_id="existing-test-run",
                status="FINISHED",
            )
        )
    ]

    monkeypatch.setattr(
        tracking,
        "MlflowClient",
        lambda tracking_uri=None: fake_client,
    )

    run_id = tracking.log_registration(
        MODEL_DATA,
        registration_id="registration-123",
    )

    assert run_id == "existing-test-run"
    assert fake_client.created_runs == []
    assert fake_client.logged_params == []
    assert fake_client.terminated_runs == []


def test_resumes_existing_running_run(monkeypatch):
    fake_client = FakeMlflowClient()
    fake_client.existing_runs = [
        SimpleNamespace(
            info=SimpleNamespace(
                run_id="running-test-run",
                status="RUNNING",
            )
        )
    ]

    monkeypatch.setattr(
        tracking,
        "MlflowClient",
        lambda tracking_uri=None: fake_client,
    )

    run_id = tracking.log_registration(
        MODEL_DATA,
        registration_id="registration-123",
    )

    assert run_id == "running-test-run"
    assert fake_client.created_runs == []
    assert fake_client.logged_params[0][0] == "running-test-run"
    assert fake_client.terminated_runs == [
        ("running-test-run", "FINISHED")
    ]



def test_creates_new_run_after_existing_failed_run(monkeypatch):
    fake_client = FakeMlflowClient()
    fake_client.existing_runs = [
        SimpleNamespace(
            info=SimpleNamespace(
                run_id="failed-test-run",
                status="FAILED",
            )
        )
    ]

    monkeypatch.setattr(
        tracking,
        "MlflowClient",
        lambda tracking_uri=None: fake_client,
    )

    run_id = tracking.log_registration(
        MODEL_DATA,
        registration_id="registration-123",
    )

    assert run_id == "new-test-run"
    assert len(fake_client.created_runs) == 1

    tags = fake_client.created_runs[0]["tags"]
    assert tags[tracking.REGISTRATION_ID_TAG] == "registration-123"

    assert fake_client.logged_params[0][0] == "new-test-run"
    assert fake_client.terminated_runs == [
        ("new-test-run", "FINISHED")
    ]
