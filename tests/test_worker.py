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

    def refresh(self, record):
        pass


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


def test_monitoring_cycle_evaluates_alert_after_persistence(monkeypatch):
    model_id = uuid4()
    model = (model_id, "test-model", "http://test/health")
    sessions = [
        FakeSession(models=[model]),
        FakeSession(),
    ]
    session_iterator = iter(sessions)
    monkeypatch.setattr(
        worker,
        "SessionLocal",
        lambda: next(session_iterator),
    )
    monkeypatch.setattr(
        worker,
        "check_endpoint",
        lambda url: {
            "status": "unhealthy",
            "http_status_code": 503,
            "latency_ms": 10.0,
            "error_message": "Service unavailable",
        },
    )
    evaluated = []

    def record_alert_evaluation(db, health_check):
        evaluated.append((db, health_check))

    monkeypatch.setattr(
        worker,
        "evaluate_health_check_alert",
        record_alert_evaluation,
    )

    summary = worker.run_monitoring_cycle()

    assert summary == {
        "checked": 1,
        "unhealthy": 1,
        "persistence_errors": 0,
    }
    assert len(sessions[1].added) == 1
    assert evaluated == [(sessions[1], sessions[1].added[0])]
    assert evaluated[0][1].model_id == model_id
    assert evaluated[0][1].status == "unhealthy"


def test_monitoring_cycle_continues_when_alert_evaluation_fails(
    monkeypatch,
    caplog,
):
    model_id = uuid4()
    model = (model_id, "test-model", "http://test/health")
    sessions = [
        FakeSession(models=[model]),
        FakeSession(),
    ]
    session_iterator = iter(sessions)
    monkeypatch.setattr(
        worker,
        "SessionLocal",
        lambda: next(session_iterator),
    )
    monkeypatch.setattr(
        worker,
        "check_endpoint",
        lambda url: {
            "status": "unhealthy",
            "http_status_code": 503,
            "latency_ms": 10.0,
            "error_message": "Service unavailable",
        },
    )

    def fail_alert_evaluation(db, health_check):
        raise RuntimeError("alert evaluation failed")

    monkeypatch.setattr(
        worker,
        "evaluate_health_check_alert",
        fail_alert_evaluation,
    )

    summary = worker.run_monitoring_cycle()

    assert summary == {
        "checked": 1,
        "unhealthy": 1,
        "persistence_errors": 0,
    }
    assert len(sessions[1].added) == 1
    assert sessions[1].added[0].model_id == model_id
    assert "Failed to evaluate health alert for test-model" in caplog.text
