
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.db.models import ModelDriftProfile, ModelDriftReport, RegisteredModel
from app.services.drift_monitoring import (
    evaluate_drift,
    upsert_drift_profile,
    validate_current_distributions,
    validate_feature_profiles,
)

REFERENCE = {
    "age": {
        "bin_edges": [0, 20, 40, 60, 80],
        "counts": [100, 250, 300, 200],
    }
}


def test_validates_reference_profile():
    result = validate_feature_profiles(REFERENCE)

    assert result["age"]["counts"] == [100.0, 250.0, 300.0, 200.0]


def test_rejects_empty_profile():
    with pytest.raises(ValueError):
        validate_feature_profiles({})


def test_rejects_unsorted_bin_edges():
    invalid = {
        "age": {
            "bin_edges": [0, 40, 20],
            "counts": [100, 200],
        }
    }

    with pytest.raises(ValueError):
        validate_feature_profiles(invalid)


def test_rejects_mismatched_bin_counts():
    invalid = {
        "age": {
            "bin_edges": [0, 20, 40],
            "counts": [100],
        }
    }

    with pytest.raises(ValueError):
        validate_feature_profiles(invalid)


def test_rejects_invalid_reference_counts():
    invalid = {
        "age": {
            "bin_edges": [0, 20, 40],
            "counts": [100, -10],
        }
    }

    with pytest.raises(ValueError):
        validate_feature_profiles(invalid)


def test_rejects_fractional_reference_counts():
    invalid = {
        "age": {
            "bin_edges": [0, 20, 40],
            "counts": [100, 200.5],
        }
    }

    with pytest.raises(ValueError):
        validate_feature_profiles(invalid)


def test_validates_current_distributions():
    current = {"age": [100, 250, 300, 200]}

    result, sample_size = validate_current_distributions(
        REFERENCE,
        current,
    )

    assert result["age"] == [100.0, 250.0, 300.0, 200.0]
    assert sample_size == 850


def test_rejects_incomplete_current_features():
    with pytest.raises(ValueError):
        validate_current_distributions(
            REFERENCE,
            {},
        )


def test_rejects_current_sample_below_minimum():
    with pytest.raises(ValueError):
        validate_current_distributions(
            REFERENCE,
            {"age": [5, 5, 5, 5]},
        )


def test_rejects_current_count_bin_mismatch():
    with pytest.raises(ValueError):
        validate_current_distributions(
            REFERENCE,
            {"age": [100, 200]},
        )


def test_rejects_fractional_current_counts():
    with pytest.raises(ValueError):
        validate_current_distributions(
            REFERENCE,
            {"age": [100, 250.5, 300, 200]},
        )


@pytest.mark.parametrize(
    ("warning_threshold", "critical_threshold"),
    [
        (True, 0.2),
        (0.1, False),
        ("0.1", 0.2),
        (0.1, "0.2"),
        (float("nan"), 0.2),
        (0.1, float("inf")),
    ],
)
def test_rejects_invalid_drift_thresholds(
    test_db,
    monkeypatch,
    warning_threshold,
    critical_threshold,
):
    monkeypatch.setattr(
        "app.services.drift_monitoring.get_model",
        lambda *_: object(),
    )

    with pytest.raises(ValueError, match="Invalid drift thresholds"):
        upsert_drift_profile(
            test_db,
            uuid4(),
            REFERENCE,
            warning_threshold,
            critical_threshold,
        )


def test_rejects_different_feature_sample_sizes():
    profile = {
        "age": REFERENCE["age"],
        "income": {
            "bin_edges": [0, 100, 200],
            "counts": [100, 200],
        },
    }

    with pytest.raises(ValueError):
        validate_current_distributions(
            profile,
            {
                "age": [100, 250, 300, 200],
                "income": [100, 100],
            },
        )


def test_evaluate_drift_persists_report(test_db):
    model = RegisteredModel(
        name="drift-test-model",
        version="1.0",
        framework="xgboost",
        task_type="regression",
        input_schema={},
        metadata_json={},
    )
    test_db.add(model)
    test_db.commit()
    test_db.add(
        ModelDriftProfile(
            model_id=model.id,
            feature_profiles=REFERENCE,
            warning_threshold=0.1,
            critical_threshold=0.2,
        )
    )
    test_db.commit()

    report = evaluate_drift(
        test_db,
        model.id,
        {"age": [100, 250, 300, 200]},
    )
    assert report is not None

    persisted_report = test_db.scalar(
        select(ModelDriftReport).where(
            ModelDriftReport.id == report.id
        )
    )
    assert persisted_report is not None
    assert persisted_report.status == "stable"
    assert persisted_report.sample_size == 850
    assert persisted_report.feature_scores["age"]["status"] == "stable"
