"""Train candidates, track every run, and promote a model only if it earns it.

python -m demand.train                       # on all the data
python -m demand.train --until 2011-12-31    # as if today were that date
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demand import registry
from demand.data import DATA, load, training_table

log = logging.getLogger(__name__)
HOLDOUT_DAYS = 28
# MLflow refuses tree models by default, because a tampered file could crash the process that loads it.
# This registry holds only models trained by this code. Never point it at a registry others can write to.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
CANDIDATES = {
    "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 3, 9))),
    "forest": lambda: RandomForestRegressor(200, min_samples_leaf=3, random_state=0, n_jobs=-1),
    "boosting": lambda: GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, subsample=0.8, random_state=0),
}


@dataclass(frozen=True)
class Outcome:
    model: str
    version: int
    promoted: bool
    reason: str
    holdout_mae: float
    champion_mae: float | None
    baseline_mae: float


def cross_validate(make, x: pd.DataFrame, y: pd.Series) -> float:
    """Always trains on the past and tests on the future."""
    errors = []
    for train, test in TimeSeriesSplit(n_splits=4, test_size=HOLDOUT_DAYS).split(x):
        model = make().fit(x.iloc[train], y.iloc[train])
        errors.append(mean_absolute_error(y.iloc[test], model.predict(x.iloc[test])))
    return float(np.mean(errors))


def train(frame: pd.DataFrame, client=None) -> Outcome:
    client = client or registry.connect()
    x, y = training_table(frame)
    if len(x) < HOLDOUT_DAYS * 6:
        raise ValueError(f"Need at least {HOLDOUT_DAYS * 6} days of history. Found {len(x)}.")
    past, recent = slice(None, -HOLDOUT_DAYS), slice(-HOLDOUT_DAYS, None)
    until = str(x.index[-1].date())

    with mlflow.start_run(run_name=f"train until {until}"):
        mlflow.log_params({"until": until, "rows": len(x), "holdout_days": HOLDOUT_DAYS})
        scores = {}
        for name, make in CANDIDATES.items():
            # The holdout stays out of model selection, so its score is a fair one.
            scores[name] = cross_validate(make, x.iloc[past], y.iloc[past])
            mlflow.log_metric(f"cv_mae_{name}", scores[name])
        best = min(scores, key=scores.get)
        trial = CANDIDATES[best]().fit(x.iloc[past], y.iloc[past])
        holdout = float(mean_absolute_error(y.iloc[recent], trial.predict(x.iloc[recent])))
        baseline = float(mean_absolute_error(y.iloc[recent], x["last_week"].iloc[recent]))

        current = registry.champion(client)
        rival = None
        if current:
            rival = float(mean_absolute_error(y.iloc[recent], registry.load_version(current).predict(x.iloc[recent])))
        if holdout >= baseline:
            promoted, reason = False, "It is no better than repeating last week"
        elif rival is not None and holdout >= rival:
            promoted, reason = False, "The current model is still better"
        else:
            promoted, reason = True, "It has the lowest error on the last 28 days"

        # Judged on the holdout, then refitted on everything so the newest days aren't wasted.
        final = CANDIDATES[best]().fit(x, y)
        mlflow.log_param("model", best)
        mlflow.log_metrics(
            {"holdout_mae": holdout, "baseline_mae": baseline} | ({"champion_mae": rival} if rival else {})
        )
        mlflow.set_tags({"promoted": promoted, "reason": reason})
        logged = mlflow.sklearn.log_model(
            final,
            name="model",
            signature=infer_signature(x, final.predict(x)),
            registered_model_name=registry.NAME,
            skops_trusted_types=TRUSTED_TYPES,
        )
    version = int(logged.registered_model_version)
    client.set_model_version_tag(registry.NAME, str(version), "until", until)
    client.set_model_version_tag(registry.NAME, str(version), "holdout_mae", f"{holdout:.1f}")
    if promoted:
        client.set_registered_model_alias(registry.NAME, registry.CHAMPION, str(version))
    log.info("trained version=%s model=%s holdout_mae=%.0f promoted=%s", version, best, holdout, promoted)
    return Outcome(best, version, promoted, reason, holdout, rival, baseline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--until", help="last day of training data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    print(json.dumps(asdict(train(load(DATA).loc[: args.until])), indent=2))


if __name__ == "__main__":
    main()
