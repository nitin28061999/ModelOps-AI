
import math
from numbers import Real

DEFAULT_WARNING_THRESHOLD = 0.10
DEFAULT_CRITICAL_THRESHOLD = 0.20
EPSILON = 1e-6


def _validate_counts(
    counts: list[int | float],
    name: str,
) -> None:
    """Validate a histogram's bin counts."""

    if not isinstance(counts, list) or not counts:
        raise ValueError(f"{name} must be a non-empty list")

    for count in counts:
        if (
            isinstance(count, bool)
            or not isinstance(count, Real)
            or not math.isfinite(count)
            or count < 0
        ):
            raise ValueError(
                f"{name} must contain finite, non-negative numbers"
            )

    if sum(counts) <= 0:
        raise ValueError(f"{name} must have a positive total")


def calculate_psi(
    reference_counts: list[int | float],
    current_counts: list[int | float],
    epsilon: float = EPSILON,
) -> float:
    """
    Calculate Population Stability Index (PSI).

    Both histograms must use the same predefined bin boundaries.
    """

    _validate_counts(reference_counts, "reference_counts")
    _validate_counts(current_counts, "current_counts")

    if len(reference_counts) != len(current_counts):
        raise ValueError(
            "Reference and current distributions must have "
            "the same number of bins"
        )

    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, Real)
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be a positive finite number")

    reference_total = sum(reference_counts)
    current_total = sum(current_counts)
    bin_count = len(reference_counts)

    psi = 0.0

    for reference, current in zip(
        reference_counts,
        current_counts,
    ):
        expected_pct = (
            (reference + epsilon)
            / (reference_total + epsilon * bin_count)
        )

        actual_pct = (
            (current + epsilon)
            / (current_total + epsilon * bin_count)
        )

        psi += (
            (actual_pct - expected_pct)
            * math.log(actual_pct / expected_pct)
        )

    return float(psi)


def classify_drift(
    psi: float,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
) -> str:
    """Classify drift using configurable PSI thresholds."""

    if (
        isinstance(psi, bool)
        or not isinstance(psi, Real)
        or not math.isfinite(psi)
        or psi < 0
    ):
        raise ValueError("psi must be a finite, non-negative number")

    if (
        isinstance(warning_threshold, bool)
        or not isinstance(warning_threshold, Real)
        or not math.isfinite(warning_threshold)
        or warning_threshold < 0
    ):
        raise ValueError("warning_threshold must be non-negative")

    if (
        isinstance(critical_threshold, bool)
        or not isinstance(critical_threshold, Real)
        or not math.isfinite(critical_threshold)
        or critical_threshold <= warning_threshold
    ):
        raise ValueError(
            "critical_threshold must be greater than warning_threshold"
        )

    if psi >= critical_threshold:
        return "critical"

    if psi >= warning_threshold:
        return "warning"

    return "stable"
