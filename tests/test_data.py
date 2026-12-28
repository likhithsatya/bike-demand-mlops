import pandas as pd
import pytest

from demand.data import FEATURES, HORIZON, DataError, check, features, training_table


def raw(**changes):
    row = {"dteday": "2012-01-01", "temp": 5, "hum": 50, "windspeed": 9, "weather": "GOOD", "workday": "Y", "cnt": 10}
    return pd.DataFrame([row, {**row, "dteday": "2012-01-02", **changes}])


def test_every_problem_is_listed():
    with pytest.raises(DataError) as error:
        check(raw(temp=99, weather="SNOWNADO", cnt=None))
    assert all(word in str(error.value) for word in ("temp", "SNOWNADO", "cnt"))


@pytest.mark.parametrize("change", [{"dteday": "2012-01-01"}, {"dteday": "soon"}, {"weather": None}, {"hum": -1}])
def test_bad_rows_are_refused(change):
    with pytest.raises(DataError):
        check(raw(**change))


def test_missing_column():
    with pytest.raises(DataError, match="hum"):
        check(raw().drop(columns="hum"))


def test_features_never_see_the_answer_or_the_day_before(frame):
    """Change the last days' rentals: features for a day must not move unless the change is old enough."""
    day = frame.index[-1]
    before = features(frame).loc[day]
    changed = frame.copy()
    changed.loc[changed.index > day - pd.Timedelta(days=HORIZON), "cnt"] = 99_999
    pd.testing.assert_series_equal(before, features(changed).loc[day])
    changed.loc[day - pd.Timedelta(days=HORIZON), "cnt"] = 99_999
    assert features(changed).loc[day, "recent_mean"] != before["recent_mean"]


def test_lags_follow_the_calendar_across_gaps(frame):
    gap = frame.drop(frame.index[-5])
    day = frame.index[-1]
    assert features(gap).loc[day, "last_week"] == frame.loc[day - pd.Timedelta(days=7), "cnt"]


def test_answer_parts_are_not_features(frame):
    assert not {"casual", "registered", "cnt"} & set(FEATURES)
    table, target = training_table(frame)
    assert len(table) == len(target) > 600 and not table.isna().any(axis=None)
