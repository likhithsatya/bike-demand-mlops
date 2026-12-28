import pytest

from demand import registry
from demand.replay import replay
from demand.train import train


def test_training_registers_and_promotes_only_when_better(frame, client):
    first = train(frame.loc[:"2011-12-31"], client)
    assert first.promoted and first.holdout_mae < first.baseline_mae
    assert int(registry.champion(client).version) == first.version

    again = train(frame.loc[:"2011-12-31"], client)  # same data: no better than what is serving
    assert not again.promoted
    assert int(registry.champion(client).version) == first.version

    runs = client.search_runs([client.get_experiment_by_name(registry.NAME).experiment_id])
    assert len(runs) == 2 and all("cv_mae_ridge" in run.data.metrics for run in runs)


def test_too_little_history_is_refused(frame, client):
    with pytest.raises(ValueError, match="days of history"):
        train(frame.head(100), client)


def test_replay_shows_monitoring_pays_off(frame):
    def average(policy):
        months = replay(frame, policy, "2012-01", "2012-05")
        return sum(m["mae"] for m in months) / len(months)

    assert average("when error rises") < average("never") * 0.8
