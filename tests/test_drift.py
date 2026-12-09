
import pytest

from app.services.drift import calculate_psi, classify_drift


def test_identical_distributions_have_zero_psi():
    psi = calculate_psi(
        [100, 200, 300],
        [100, 200, 300],
    )

    assert psi == pytest.approx(0.0)


def test_psi_detects_distribution_change():
    psi = calculate_psi(
        [500, 300, 200],
        [100, 300, 600],
    )

    assert psi > 0.2


def test_psi_is_non_negative():
    psi = calculate_psi(
        [100, 200, 300],
        [200, 200, 200],
    )

    assert psi >= 0


def test_psi_handles_zero_count_bins():
    psi = calculate_psi(
        [100, 0, 100],
        [0, 100, 100],
    )

    assert psi > 0
    assert psi < float("inf")


def test_psi_rejects_different_bin_counts():
    with pytest.raises(ValueError):
        calculate_psi(
            [100, 200],
            [100, 200, 300],
        )


@pytest.mark.parametrize(
    "counts",
    [
        [],
        [0, 0],
        [-1, 100],
        [float("nan"), 100],
        [float("inf"), 100],
    ],
)
def test_psi_rejects_invalid_counts(counts):
    with pytest.raises(ValueError):
        calculate_psi(counts, [100, 100])


def test_stable_classification():
    assert classify_drift(0.05) == "stable"


def test_warning_classification():
    assert classify_drift(0.15) == "warning"


def test_critical_classification():
    assert classify_drift(0.25) == "critical"


def test_custom_thresholds():
    assert classify_drift(
        0.30,
        warning_threshold=0.20,
        critical_threshold=0.40,
    ) == "warning"


def test_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        classify_drift(
            0.15,
            warning_threshold=0.20,
            critical_threshold=0.10,
        )
