from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from app import worker


class FakeSession:
    def __init__(self, models=(), fail_commit=False):
        self.models = models
        self.fail_commit = fail_commit
        self.added = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, statement):
        return SimpleNamespace(all=lambda: self.models)

    def add(self, record):
        self.added.append(record)

    def commit(self):
        if self.fail_commit:
            raise SQLAlchemyError("database write failed")


def test_monitoring_cycle_continues_after_check_and_persistence_errors(
    monkeypatch,
):
    first_model = (uuid4(), "first-model", "http://first/health")
    second_model = (uuid4(), "second-model", "http://second/health")
    sessions = [
        FakeSession(models=[first_model, second_model]),
        FakeSession(fail_commit=True),
        FakeSession(),
    ]
    session_iterator = iter(sessions)
    monkeypatch.setattr(
        worker,
        "SessionLocal",
        lambda: next(session_iterator),
    )

    def check_endpoint(url):
        if url == first_model[2]:
            raise RuntimeError("unexpected failure")
        return {
            "status": "healthy",
            "http_status_code": 200,
            "latency_ms": 1.0,
            "error_message": None,
        }

    monkeypatch.setattr(worker, "check_endpoint", check_endpoint)

    summary = worker.run_monitoring_cycle()

    assert summary == {
        "checked": 1,
        "unhealthy": 0,
        "persistence_errors": 1,
    }
    assert sessions[1].added[0].model_id == first_model[0]
    assert sessions[1].added[0].status == "unhealthy"
    assert sessions[2].added[0].model_id == second_model[0]
    assert sessions[2].added[0].status == "healthy"
