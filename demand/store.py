"""Observed days and served forecasts, in SQLite."""

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    day TEXT PRIMARY KEY, temp REAL NOT NULL, hum REAL NOT NULL, windspeed REAL NOT NULL,
    weather TEXT NOT NULL, workday TEXT NOT NULL, cnt INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY, day TEXT NOT NULL, version INTEGER NOT NULL, predicted REAL NOT NULL, made_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS forecasts_day ON forecasts (day);
"""
COLUMNS = ["temp", "hum", "windspeed", "weather", "workday", "cnt"]


class Store:
    def __init__(self, path: Path, seed: pd.DataFrame | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        if seed is not None and not self._db.execute("SELECT 1 FROM days LIMIT 1").fetchone():
            rows = [(str(day.date()), *values) for day, *values in seed[COLUMNS].itertuples()]
            with self._db:
                self._db.executemany("INSERT INTO days VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    def frame(self) -> pd.DataFrame:
        with self._lock:
            frame = pd.read_sql_query("SELECT * FROM days ORDER BY day", self._db, parse_dates=["day"])
        return frame.set_index("day")

    def add_day(self, day: str, values: dict) -> bool:
        """Returns False if that day is already recorded. History is never overwritten."""
        with self._lock, self._db:
            sql = "INSERT INTO days VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING"
            return self._db.execute(sql, (day, *(values[c] for c in COLUMNS))).rowcount > 0

    def add_forecast(self, day: str, version: int, predicted: float) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO forecasts (day, version, predicted, made_at) VALUES (?, ?, ?, ?)",
                (day, version, predicted, datetime.now(UTC).isoformat(timespec="seconds")),
            )

    def scored(self, version: int, limit: int = 28) -> pd.DataFrame:
        """The latest forecast for each day whose real rentals are known, for one model version."""
        sql = """SELECT f.day, f.predicted, d.cnt AS actual FROM forecasts f JOIN days d ON d.day = f.day
                 WHERE f.id IN (SELECT MAX(id) FROM forecasts WHERE version = ? GROUP BY day)
                 ORDER BY f.day DESC LIMIT ?"""
        with self._lock:
            return pd.read_sql_query(sql, self._db, params=(version, limit), parse_dates=["day"]).set_index("day")[::-1]
