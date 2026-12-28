"""Replay 2012 month by month with a model first trained on 2011, and compare retraining policies.

python -m demand.replay        # writes docs/replay.json

Each month is predicted before its data is used for anything else, as it would be in real life.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error

from demand import registry
from demand.data import ROOT, features, load, training_table
from demand.monitor import check
from demand.train import train

POLICIES = ("never", "when error rises", "every month")


def replay(frame: pd.DataFrame, policy: str, start: str = "2012-01", end: str = "2012-12") -> list[dict]:
    with tempfile.TemporaryDirectory() as folder:
        client = registry.connect(f"sqlite:///{Path(folder) / 'mlflow.db'}")
        first = pd.Period(start) - 1
        train(frame.loc[: str(first.end_time.date())], client)
        trained_until = first.end_time
        months = []
        for month in pd.period_range(start, end, freq="M"):
            table = features(frame).loc[str(month)].dropna()
            actual = frame.loc[table.index, "cnt"]
            champion = registry.champion(client)
            predicted = registry.load_version(champion).predict(table)
            reference = training_table(frame.loc[:trained_until])[0]
            health = check(reference, table, actual, predicted, float(champion.tags["holdout_mae"]))
            row = {
                "month": str(month),
                "version": int(champion.version),
                "mae": round(health.mae),
                "baseline_mae": round(mean_absolute_error(actual, table["last_week"])),
                "mean_rentals": round(actual.mean()),
                "drifted": list(health.drifted),
                "reason": health.reason,
                "retrained": False,
                "promoted": False,
            }
            if policy == "every month" or (policy == "when error rises" and health.retrain):
                outcome = train(frame.loc[: str(month.end_time.date())], client)
                row |= {"retrained": True, "promoted": outcome.promoted}
                if outcome.promoted:
                    trained_until = month.end_time
            months.append(row)
        return months


def main() -> None:
    frame = load()
    report = {policy: replay(frame, policy) for policy in POLICIES}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "replay.json").write_text(json.dumps(report, indent=1))
    for policy, months in report.items():
        mae = sum(m["mae"] for m in months) / len(months)
        print(f"{policy:18} MAE {mae:5.0f}  training runs {sum(m['retrained'] for m in months):2}", end="  ")
        print(f"promoted {sum(m['promoted'] for m in months)}")
    baseline = sum(m["baseline_mae"] for m in report["never"]) / 12
    print(f"{'repeat last week':18} MAE {baseline:5.0f}")


if __name__ == "__main__":
    main()
