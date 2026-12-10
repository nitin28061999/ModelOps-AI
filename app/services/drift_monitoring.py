
import math
from numbers import Integral, Real
from uuid import UUID
import logging
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.services.alerting import evaluate_drift_report_alerts
from app.db.models import ModelDriftProfile, ModelDriftReport
from app.services.drift import calculate_psi, classify_drift
from app.services.registry import get_model
logger = logging.getLogger(__name__)

MAX_FEATURES = 100
MAX_BINS = 100
MAX_FEATURE_NAME_LENGTH = 100
MIN_SAMPLE_SIZE = 30


def _is_valid_count(value: object) -> bool:
    """Return whether a histogram count is a nonnegative integer."""

    return (
        isinstance(value, Integral)
        and not isinstance(value, bool)
        and int(value) >= 0
    )


def validate_feature_profiles(
    feature_profiles: dict,
) -> dict:
    """Validate and normalize reference feature distributions."""

    if not isinstance(feature_profiles, dict) or not feature_profiles:
        raise ValueError("feature_profiles must be a non-empty object")

    if len(feature_profiles) > MAX_FEATURES:
        raise ValueError("Too many features")

    validated = {}

    for feature, profile in feature_profiles.items():
        if (
            not isinstance(feature, str)
            or not feature
            or len(feature) > MAX_FEATURE_NAME_LENGTH
        ):
            raise ValueError("Invalid feature name")

        if not isinstance(profile, dict):
            raise TypeError(f"Invalid profile for feature: {feature}")

        if set(profile) != {"bin_edges", "counts"}:
            raise ValueError(
                f"{feature} must contain only bin_edges and counts"
            )

        edges = profile["bin_edges"]
        counts = profile["counts"]

        if not isinstance(edges, list) or not isinstance(counts, list):
            raise TypeError(f"Invalid bins for feature: {feature}")

        if not 2 <= len(edges) <= MAX_BINS + 1:
            raise ValueError(f"Invalid number of bin edges for {feature}")

        if len(counts) != len(edges) - 1:
            raise ValueError(f"Bin count mismatch for {feature}")

        normalized_edges = []

        for edge in edges:
            if (
                isinstance(edge, bool)
                or not isinstance(edge, Real)
                or not math.isfinite(edge)
            ):
                raise ValueError(f"Invalid bin edge for {feature}")

            normalized_edges.append(float(edge))

        if any(
            right <= left
            for left, right in zip(  # noqa: RUF007
                normalized_edges,
                normalized_edges[1:],
            )
        ):
            raise ValueError(f"Bin edges must be strictly increasing for {feature}")

        if any(not _is_valid_count(count) for count in counts):
            raise ValueError(
                f"Reference counts for {feature} must be nonnegative integers"
            )

        if sum(counts) <= 0:
            raise ValueError(f"Reference counts must have a positive total for {feature}")

        validated[feature] = {
            "bin_edges": normalized_edges,
            "counts": [float(count) for count in counts],
        }

    return validated


def validate_current_distributions(
    profile: dict,
    current_distributions: dict,
) -> tuple[dict, int]:
    """Validate current counts against the stored reference profile."""

    if not isinstance(current_distributions, dict):
        raise ValueError("current_distributions must be an object")  # noqa: TRY004

    if set(current_distributions) != set(profile):
        raise ValueError("Current features must match reference features")

    validated = {}
    sample_sizes = set()

    for feature, reference in profile.items():
        counts = current_distributions[feature]

        if not isinstance(counts, list):
            raise ValueError(f"Current counts for {feature} must be a list")  # noqa: TRY004

        if len(counts) != len(reference["counts"]):
            raise ValueError(f"Current bin count mismatch for {feature}")

        if any(not _is_valid_count(count) for count in counts):
            raise ValueError(
                f"Current counts for {feature} must be nonnegative integers"
            )

        total = sum(counts)

        if total < MIN_SAMPLE_SIZE:
            raise ValueError(
                f"Current sample size for {feature} must be at least {MIN_SAMPLE_SIZE}"
            )

        validated[feature] = [float(count) for count in counts]
        sample_sizes.add(total)

    if len(sample_sizes) != 1:
        raise ValueError(
            "All features must have the same current sample size"
        )

    return validated, int(next(iter(sample_sizes)))


def upsert_drift_profile(
    db: Session,
    model_id: UUID,
    feature_profiles: dict,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.20,
):
    """Create or replace a model's reference drift profile."""

    model = get_model(db, model_id)

    if model is None:
        return None

    validated = validate_feature_profiles(feature_profiles)

    if (
        isinstance(warning_threshold, bool)
        or isinstance(critical_threshold, bool)
        or not isinstance(warning_threshold, Real)
        or not isinstance(critical_threshold, Real)
        or not math.isfinite(warning_threshold)
        or not math.isfinite(critical_threshold)
        or warning_threshold < 0
        or critical_threshold <= warning_threshold
    ):
        raise ValueError("Invalid drift thresholds")

    statement = select(ModelDriftProfile).where(
        ModelDriftProfile.model_id == model_id
    )

    profile = db.scalar(statement)

    if profile is None:
        profile = ModelDriftProfile(
            model_id=model_id,
            feature_profiles=validated,
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )
        db.add(profile)
    else:
        profile.feature_profiles = validated
        profile.warning_threshold = warning_threshold
        profile.critical_threshold = critical_threshold

    try:
        db.commit()
        db.refresh(profile)
    except Exception:
        db.rollback()
        raise

    return profile


def evaluate_drift(
    db: Session,
    model_id: UUID,
    current_distributions: dict,
):
    """Evaluate feature drift and persist a report."""

    model = get_model(db, model_id)

    if model is None:
        return None

    profile = db.scalar(
        select(ModelDriftProfile).where(
            ModelDriftProfile.model_id == model_id
        )
    )

    if profile is None:
        raise ValueError("Reference drift profile has not been configured")

    current, sample_size = validate_current_distributions(
        profile.feature_profiles,
        current_distributions,
    )

    scores = {}

    for feature, reference in profile.feature_profiles.items():
        psi = calculate_psi(
            reference["counts"],
            current[feature],
        )

        scores[feature] = {
            "psi": round(psi, 8),
            "status": classify_drift(
                psi,
                profile.warning_threshold,
                profile.critical_threshold,
            ),
        }

    feature_statuses = (item["status"] for item in scores.values())
    statuses = set(feature_statuses)

    if "critical" in statuses:
        overall_status = "critical"
    elif "warning" in statuses:
        overall_status = "warning"
    else:
        overall_status = "stable"

    report = ModelDriftReport(
        model_id=model_id,
        status=overall_status,
        feature_scores=scores,
        sample_size=sample_size,
    )

    try:
        db.add(report)
        db.commit()
        db.refresh(report)
    except Exception:
        db.rollback()
        raise

    try:
        evaluate_drift_report_alerts(db, report)
    except Exception:
        logger.exception(
            "Failed to evaluate drift alerts for model %s",
            model_id,
        )
        db.refresh(report)

    return report
