import numpy as np
import pandas as pd
import pytest

from demand.monitor import check, psi

rng = np.random.default_rng(0)


def test_psi_is_small_for_the_same_and_large_for_different():
    base = pd.Series(rng.normal(0, 1, 500))
    assert psi(base, pd.Series(rng.normal(0, 1, 500))) < 0.05
    assert psi(base, pd.Series(rng.normal(3, 1, 500))) > 1


def test_psi_handles_yes_or_no_features():
    base = pd.Series([0, 1] * 100)
    assert psi(base, pd.Series([0, 1] * 20)) < 0.05
    assert psi(base, pd.Series([1] * 40)) > 0.25


def inputs(shift=0.0):
    return pd.DataFrame({"x": rng.normal(shift, 1, 200)})


def test_only_rising_error_asks_for_retraining():
    actual = pd.Series(np.full(30, 100.0))
    shifted = inputs(5).head(30)
    calm = check(inputs(), shifted, actual, np.full(30, 105.0), expected_mae=10)
    assert calm.drifted and not calm.retrain
    alarm = check(inputs(), inputs().head(30), actual, np.full(30, 150.0), expected_mae=10)
    assert alarm.retrain and "5.0 times" in alarm.reason


def test_too_few_days():
    with pytest.raises(ValueError, match="14 days"):
        check(inputs(), inputs().head(3), pd.Series([1, 2, 3]), np.array([1, 2, 3]), 1)
