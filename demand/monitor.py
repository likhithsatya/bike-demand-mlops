"""Has the world changed, and does it matter?

Input drift (PSI) warns early, because it needs no actual rentals. But inputs also change with the
seasons, so drift alone never triggers retraining. Rising error does.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

PSI_WARNING = 0.25
ERROR_LIMIT = 1.3


@dataclass(frozen=True)
class Health:
    drifted: dict[str, float]
    mae: float
    expected_mae: float
    retrain: bool
    reason: str


def psi(reference: pd.Series, current: pd.Series, bins: int = 5) -> float:
    """Population stability index: 0 means the same distribution, over 0.25 means a large shift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # a yes-or-no feature: compare its values directly
        values = np.union1d(reference.unique(), current.unique())
        counts = [np.array([(s == v).sum() for v in values]) for s in (reference, current)]
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        counts = [np.histogram(s, edges)[0] for s in (reference, current)]
    # Half a count in every bin, so an empty one doesn't make the index infinite.
    expected, actual = ((c + 0.5) / (c + 0.5).sum() for c in counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def check(
    reference: pd.DataFrame, current: pd.DataFrame, actual: pd.Series, predicted: np.ndarray, expected_mae: float
) -> Health:
    if len(current) < 14:
        raise ValueError("Monitoring needs at least 14 days.")
    shifts = {name: round(psi(reference[name], current[name]), 3) for name in reference.columns}
    drifted = {name: value for name, value in shifts.items() if value > PSI_WARNING}
    mae = float(mean_absolute_error(actual, predicted))
    retrain = mae > expected_mae * ERROR_LIMIT
    if retrain:
        reason = f"Error is {mae / expected_mae:.1f} times what it was at training"
    elif drifted:
        reason = "Inputs have shifted, but the error is still acceptable"
    else:
        reason = "Healthy"
    return Health(drifted, mae, expected_mae, retrain, reason)
