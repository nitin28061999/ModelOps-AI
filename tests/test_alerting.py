
import pytest

from app.db.models import (
    AlertRule,  # noqa: F401
    ModelAlert,  # noqa: F401
    ModelDriftReport,
    ModelHealthCheck,
    RegisteredModel,
)
from app.services.alerting import (
    AlertNotFoundError,
    InvalidAlertStateError,
    acknowledge_alert,
    create_alert_rule,
    evaluate_drift_report_alerts,
    evaluate_health_check_alert,
    get_alert,
    list_alert_rules,
    list_alerts,
    resolve_alert,
    update_alert_rule,
)


@pytest.fixture()
def registered_model(test_db):
    model = RegisteredModel(
        name="test-model",
        version="1.0",
        framework="scikit-learn",
        task_type="classification",
        input_schema={"type": "object", "properties": {"feature": {"type": "number"}}},
        metadata_json={},
    )
    test_db.add(model)
    test_db.commit()
    test_db.refresh(model)
    return model


def add_health_check(test_db, model_id, status):
    check = ModelHealthCheck(
        model_id=model_id,
        status=status,
        http_status_code=200 if status == "healthy" else 500,
        latency_ms=25.0,
        error_message=None if status == "healthy" else "Health check failed",
    )
    test_db.add(check)
    test_db.commit()
    test_db.refresh(check)
    return check


def add_drift_report(test_db, model_id, status):
    report = ModelDriftReport(
        model_id=model_id,
        status=status,
        feature_scores={"feature": 0.25},
        sample_size=100,
    )
    test_db.add(report)
    test_db.commit()
    test_db.refresh(report)
    return report


def add_rule(test_db, model_id, condition, severity="critical", enabled=True):
    return create_alert_rule(
        test_db,
        {
            "model_id": model_id,
            "condition": condition,
            "severity": severity,
            "enabled": enabled,
        },
    )


def test_health_alert_is_created_for_unhealthy_model(
    test_db,
    registered_model,
):
    rule = add_rule(test_db, registered_model.id, "health_unhealthy")
    check = add_health_check(test_db, registered_model.id, "unhealthy")

    alert = evaluate_health_check_alert(test_db, check)

    assert alert is not None
    assert alert.model_id == registered_model.id
    assert alert.rule_id == rule.id
    assert alert.condition == "health_unhealthy"
    assert alert.severity == "critical"
    assert alert.status == "open"
    assert alert.source_health_check_id == check.id
    assert alert.source_drift_report_id is None


def test_repeated_health_failure_updates_existing_alert(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")

    first_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    first_alert = evaluate_health_check_alert(test_db, first_check)

    second_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    second_alert = evaluate_health_check_alert(test_db, second_check)

    alerts = list_alerts(test_db, model_id=registered_model.id)

    assert first_alert.id == second_alert.id # pyright: ignore[reportOptionalMemberAccess]
    assert second_alert.source_health_check_id == second_check.id # pyright: ignore[reportOptionalMemberAccess]
    assert len(alerts) == 1


def test_acknowledged_health_alert_stays_acknowledged_on_retrigger(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")

    first_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    alert = evaluate_health_check_alert(test_db, first_check)

    acknowledged = acknowledge_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]

    second_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    updated = evaluate_health_check_alert(test_db, second_check)

    assert acknowledged.status == "acknowledged"
    assert updated.status == "acknowledged" # pyright: ignore[reportOptionalMemberAccess]
    assert updated.id == alert.id # pyright: ignore[reportOptionalMemberAccess]
    assert updated.acknowledged_at is not None # pyright: ignore[reportOptionalMemberAccess]
    assert updated.source_health_check_id == second_check.id # pyright: ignore[reportOptionalMemberAccess]


def test_healthy_check_automatically_resolves_health_alert(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")

    unhealthy = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    alert = evaluate_health_check_alert(test_db, unhealthy)

    healthy = add_health_check(
        test_db,
        registered_model.id,
        "healthy",
    )
    result = evaluate_health_check_alert(test_db, healthy)

    resolved = get_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]

    assert result is None
    assert resolved.status == "resolved" # pyright: ignore[reportOptionalMemberAccess]
    assert resolved.resolved_at is not None # pyright: ignore[reportOptionalMemberAccess]


def test_disabled_health_rule_does_not_create_alert(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "health_unhealthy",
        enabled=False,
    )
    check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )

    result = evaluate_health_check_alert(test_db, check)

    assert result is None
    assert list_alerts(test_db, model_id=registered_model.id) == []


def test_disabled_health_rule_does_not_resolve_active_alert(
    test_db,
    registered_model,
):
    rule = add_rule(test_db, registered_model.id, "health_unhealthy")

    first_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    alert = evaluate_health_check_alert(test_db, first_check)

    update_alert_rule(test_db, rule.id, {"enabled": False})

    second_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    result = evaluate_health_check_alert(test_db, second_check)

    persisted = get_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]

    assert result is None
    assert persisted.status == "open" # pyright: ignore[reportOptionalMemberAccess]
    assert persisted.resolved_at is None # pyright: ignore[reportOptionalMemberAccess]


def test_warning_drift_creates_warning_incident(
    test_db,
    registered_model,
):
    rule = add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )
    report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )

    alerts = evaluate_drift_report_alerts(test_db, report)

    assert len(alerts) == 1
    assert alerts[0].rule_id == rule.id
    assert alerts[0].condition == "drift_warning"
    assert alerts[0].severity == "warning"
    assert alerts[0].status == "open"
    assert alerts[0].source_drift_report_id == report.id
    assert alerts[0].source_health_check_id is None


def test_disabled_drift_rule_does_not_create_incident(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
        enabled=False,
    )
    report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )

    alerts = evaluate_drift_report_alerts(test_db, report)

    assert alerts == []
    assert list_alerts(test_db, model_id=registered_model.id) == []


def test_disabling_drift_rule_does_not_resolve_active_incident(
    test_db,
    registered_model,
):
    rule = add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )
    first_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    alert = evaluate_drift_report_alerts(
        test_db,
        first_report,
    )[0]

    update_alert_rule(test_db, rule.id, {"enabled": False})

    second_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    alerts = evaluate_drift_report_alerts(test_db, second_report)

    persisted = get_alert(test_db, alert.id)

    assert alerts == []
    assert persisted.status == "open" # pyright: ignore[reportOptionalMemberAccess]
    assert persisted.resolved_at is None # pyright: ignore[reportOptionalMemberAccess]


def test_critical_drift_resolves_warning_and_creates_critical_incident(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )
    add_rule(
        test_db,
        registered_model.id,
        "drift_critical",
        severity="critical",
    )

    warning_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    warning_alerts = evaluate_drift_report_alerts(
        test_db,
        warning_report,
    )
    warning_alert = warning_alerts[0]

    critical_report = add_drift_report(
        test_db,
        registered_model.id,
        "critical",
    )
    critical_alerts = evaluate_drift_report_alerts(
        test_db,
        critical_report,
    )

    warning_persisted = get_alert(test_db, warning_alert.id)

    assert warning_persisted.status == "resolved" # pyright: ignore[reportOptionalMemberAccess]
    assert warning_persisted.resolved_at is not None # pyright: ignore[reportOptionalMemberAccess]

    assert len(critical_alerts) == 1
    assert critical_alerts[0].condition == "drift_critical"
    assert critical_alerts[0].status == "open"


def test_stable_drift_report_resolves_active_drift_incidents(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )
    add_rule(
        test_db,
        registered_model.id,
        "drift_critical",
        severity="critical",
    )

    warning_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    warning_alert = evaluate_drift_report_alerts(
        test_db,
        warning_report,
    )[0]

    critical_report = add_drift_report(
        test_db,
        registered_model.id,
        "critical",
    )
    critical_alert = evaluate_drift_report_alerts(
        test_db,
        critical_report,
    )[0]

    stable_report = add_drift_report(
        test_db,
        registered_model.id,
        "stable",
    )
    result = evaluate_drift_report_alerts(test_db, stable_report)

    assert result == []
    assert get_alert(test_db, warning_alert.id).status == "resolved" # pyright: ignore[reportOptionalMemberAccess]
    assert get_alert(test_db, critical_alert.id).status == "resolved" # pyright: ignore[reportOptionalMemberAccess]


def test_repeated_drift_warning_updates_existing_incident(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )

    first_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    first_alert = evaluate_drift_report_alerts(
        test_db,
        first_report,
    )[0]

    second_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    second_alert = evaluate_drift_report_alerts(
        test_db,
        second_report,
    )[0]

    alerts = list_alerts(test_db, model_id=registered_model.id)

    assert first_alert.id == second_alert.id
    assert second_alert.source_drift_report_id == second_report.id
    assert len(alerts) == 1


def test_manual_resolution_retains_incident_history(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")

    check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    alert = evaluate_health_check_alert(test_db, check)

    resolved = resolve_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]

    assert resolved.status == "resolved"
    assert resolved.resolved_at is not None
    assert resolved.first_triggered_at is not None
    assert resolved.last_triggered_at is not None


def test_resolved_alert_cannot_be_acknowledged(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")

    check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    alert = evaluate_health_check_alert(test_db, check)

    resolve_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]

    with pytest.raises(InvalidAlertStateError):
        acknowledge_alert(test_db, alert.id) # pyright: ignore[reportOptionalMemberAccess]


def test_acknowledging_unknown_alert_raises_not_found(
    test_db,
):
    import uuid

    with pytest.raises(AlertNotFoundError):
        acknowledge_alert(test_db, uuid.uuid4())


def test_resolving_unknown_alert_raises_not_found(
    test_db,
):
    import uuid

    with pytest.raises(AlertNotFoundError):
        resolve_alert(test_db, uuid.uuid4())


def test_alert_rule_listing_and_filtering(
    test_db,
    registered_model,
):
    add_rule(test_db, registered_model.id, "health_unhealthy")
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )

    rules = list_alert_rules(test_db, model_id=registered_model.id)

    assert len(rules) == 2
    assert {rule.condition for rule in rules} == {
        "health_unhealthy",
        "drift_warning",
    }


def test_alert_listing_supports_status_and_severity_filters(
    test_db,
    registered_model,
):
    add_rule(
        test_db,
        registered_model.id,
        "health_unhealthy",
        severity="critical",
    )
    add_rule(
        test_db,
        registered_model.id,
        "drift_warning",
        severity="warning",
    )

    health_check = add_health_check(
        test_db,
        registered_model.id,
        "unhealthy",
    )
    health_alert = evaluate_health_check_alert(test_db, health_check)

    drift_report = add_drift_report(
        test_db,
        registered_model.id,
        "warning",
    )
    evaluate_drift_report_alerts(test_db, drift_report)

    warning_alerts = list_alerts(
        test_db,
        model_id=registered_model.id,
        severity="warning",
    )
    open_alerts = list_alerts(
        test_db,
        model_id=registered_model.id,
        status="open",
    )

    assert len(warning_alerts) == 1
    assert warning_alerts[0].condition == "drift_warning"
    assert len(open_alerts) == 2
    assert health_alert.status == "open" # pyright: ignore[reportOptionalMemberAccess]


def test_update_alert_rule_changes_severity_and_enabled_state(
    test_db,
    registered_model,
):
    rule = add_rule(
        test_db,
        registered_model.id,
        "health_unhealthy",
    )

    updated = update_alert_rule(
        test_db,
        rule.id,
        {"severity": "warning", "enabled": False},
    )

    assert updated.severity == "warning" # pyright: ignore[reportOptionalMemberAccess]
    assert updated.enabled is False # pyright: ignore[reportOptionalMemberAccess]


def test_update_unknown_alert_rule_returns_none(test_db):
    import uuid

    result = update_alert_rule(
        test_db,
        uuid.uuid4(),
        {"enabled": False},
    )

    assert result is None
