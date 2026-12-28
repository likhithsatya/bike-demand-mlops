import os
from functools import cache

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from demand.data import ROOT

NAME = "bike-demand"
CHAMPION = "champion"


def connect(uri: str | None = None) -> MlflowClient:
    """Everything lives in one local SQLite file unless MLFLOW_TRACKING_URI points at a server."""
    state = ROOT / "state"
    state.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{state / 'mlflow.db'}")
    mlflow.set_experiment(NAME)
    return MlflowClient()


def champion(client: MlflowClient):
    """The version now serving, or None before the first training run."""
    try:
        return client.get_model_version_by_alias(NAME, CHAMPION)
    except MlflowException:
        return None


@cache
def load(uri: str, version: str):
    """Models never change once registered, so each version is read once."""
    return mlflow.sklearn.load_model(f"models:/{NAME}/{version}")


def load_version(version) -> object:
    return load(mlflow.get_tracking_uri(), str(version.version))
