"""Load, check and prepare the daily data.

A forecast for a day is made two days ahead, so features use rentals only up to two days before.
"""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DEMAND_DATA", ROOT / "data" / "bike_daily.csv"))
HORIZON = 2
WEATHER = {"GOOD": 0, "MISTY": 1, "BAD": 2}
RANGES = {"temp": (-30, 50), "hum": (0, 100), "windspeed": (0, 150), "cnt": (0, 100_000)}
FEATURES = ["temp", "hum", "windspeed", "weather", "weekday", "workday", "day_of_year", "last_week", "recent_mean"]
HISTORY_DAYS = 28 + HORIZON


class DataError(ValueError):
    pass


def check(frame: pd.DataFrame) -> pd.DataFrame:
    """Refuse bad data with a list of every problem, instead of training on it."""
    missing = {"dteday", "workday", "weather", *RANGES} - set(frame.columns)
    if missing:
        raise DataError(f"Missing columns: {', '.join(sorted(missing))}")
    problems = []
    dates = pd.to_datetime(frame["dteday"], errors="coerce")
    if dates.isna().any():
        problems.append(f"{int(dates.isna().sum())} unreadable dates")
    if dates.duplicated().any():
        problems.append(f"{int(dates.duplicated().sum())} repeated dates")
    for column, (low, high) in RANGES.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if bad := int((~values.between(low, high)).sum()):
            problems.append(f"{bad} values of {column} missing or outside {low} to {high}")
    if unknown := set(frame["weather"].dropna()) - WEATHER.keys():
        problems.append(f"Unknown weather: {', '.join(map(str, sorted(unknown, key=str)))}")
    if frame["weather"].isna().any():
        problems.append("Missing weather")
    if problems:
        raise DataError("; ".join(problems))
    return frame.assign(dteday=dates).sort_values("dteday").reset_index(drop=True)


def load(path: Path = DATA) -> pd.DataFrame:
    """Dates become the index. `casual` and `registered` are left out: they add up to the answer."""
    frame = check(pd.read_csv(path))
    return frame.set_index("dteday")[["temp", "hum", "windspeed", "weather", "workday", "cnt"]]


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Lags follow the calendar, so a missing day never shifts the others."""
    daily = frame["cnt"].asfreq("D")
    known = daily.shift(HORIZON)
    table = pd.DataFrame(
        {
            "temp": frame["temp"],
            "hum": frame["hum"],
            "windspeed": frame["windspeed"],
            "weather": frame["weather"].map(WEATHER),
            "weekday": frame.index.day_of_week,
            "workday": (frame["workday"] == "Y").astype(int),
            "day_of_year": frame.index.day_of_year,
            "last_week": daily.shift(7).reindex(frame.index),
            "recent_mean": known.rolling(28, min_periods=14).mean().reindex(frame.index),
        },
        index=frame.index,
    )
    return table[FEATURES].astype(float)


def training_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    table = features(frame).dropna()
    return table, frame.loc[table.index, "cnt"]
