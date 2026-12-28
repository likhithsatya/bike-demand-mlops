import json
import os
import secrets
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from demand import registry
from demand.data import ROOT, features, load, training_table
from demand.monitor import check
from demand.store import Store
from demand.train import train

STATIC = Path(__file__).parent / "static"


class Conditions(BaseModel):
    day: date
    temp: float = Field(ge=-30, le=50, description="Celsius", examples=[12.5])
    hum: float = Field(ge=0, le=100, description="Relative humidity, percent", examples=[60])
    windspeed: float = Field(ge=0, le=150, description="km/h", examples=[12])
    weather: Literal["GOOD", "MISTY", "BAD"]
    workday: Literal["Y", "N"]


class Observed(Conditions):
    cnt: int = Field(ge=0, le=100_000, description="Rentals that day", examples=[4200])


def check_key(x_api_key: Annotated[str, Header()] = "") -> None:
    expected = os.getenv("DEMAND_API_KEY", "")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Send the right key in the X-API-Key header.")


def create_app(folder: Path | None = None, seed: pd.DataFrame | None = None) -> FastAPI:
    metrics = CollectorRegistry()
    served = Counter("forecasts_total", "Forecasts served", ["version"], registry=metrics)
    latency = Histogram("forecast_seconds", "Time to answer a forecast", registry=metrics)
    error = Gauge("model_mae", "Mean absolute error over the last 28 scored days", registry=metrics)
    training = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        place = folder or ROOT / "state"
        app.state.store = Store(place / "demand.db", load() if seed is None else seed)
        app.state.client = registry.connect(f"sqlite:///{place / 'mlflow.db'}" if folder else None)
        if registry.champion(app.state.client) is None:
            train(app.state.store.frame(), app.state.client)
        yield

    app = FastAPI(title="Bike Demand", version="1.0.0", lifespan=lifespan)
    secured = [Depends(check_key)]

    @app.get("/health")
    def health(request: Request) -> dict:
        champion = registry.champion(request.app.state.client)
        if champion is None:
            raise HTTPException(503, "No model is being served.")
        return {"status": "ok", "version": int(champion.version)}

    @app.get("/model")
    def model(request: Request) -> list[dict]:
        client = request.app.state.client
        current = registry.champion(client)
        versions = client.search_model_versions(f"name = '{registry.NAME}'")
        return [
            {
                "version": int(v.version),
                "trained_until": v.tags.get("until"),
                "holdout_mae": float(v.tags["holdout_mae"]),
                "serving": bool(current and v.version == current.version),
            }
            for v in sorted(versions, key=lambda v: -int(v.version))
        ]

    @app.post("/predict", dependencies=secured)
    def predict(request: Request, body: Conditions) -> dict:
        with latency.time():
            store, champion = request.app.state.store, registry.champion(request.app.state.client)
            if champion is None:
                raise HTTPException(503, "No model is being served.")
            row = body.model_dump(exclude={"day"}) | {"cnt": None}
            day = pd.Timestamp(body.day)
            history = store.frame()
            history = history[(history.index < day) & (history.index >= day - pd.Timedelta(days=60))]
            table = features(pd.concat([history, pd.DataFrame([row], index=[day])]).astype({"cnt": float})).loc[[day]]
            if table.isna().any(axis=None):
                raise HTTPException(422, "There isn't enough recent rental history before this day.")
            predicted = max(0.0, float(registry.load_version(champion).predict(table)[0]))
            store.add_forecast(str(body.day), int(champion.version), predicted)
        served.labels(champion.version).inc()
        return {"day": body.day, "rentals": round(predicted), "version": int(champion.version)}

    @app.post("/observed", dependencies=secured, status_code=201)
    def observed(request: Request, body: Observed) -> dict:
        if not request.app.state.store.add_day(str(body.day), body.model_dump(exclude={"day"})):
            raise HTTPException(409, "That day is already recorded.")
        return {"day": body.day}

    @app.get("/monitor", dependencies=secured)
    def monitor(request: Request) -> dict:
        store, champion = request.app.state.store, registry.champion(request.app.state.client)
        if champion is None:
            raise HTTPException(503, "No model is being served.")
        scored = store.scored(int(champion.version))
        if len(scored) < 14:
            return {"status": "waiting", "reason": f"{len(scored)} of 14 days have both a forecast and a result."}
        frame = store.frame()
        reference = training_table(frame.loc[: champion.tags["until"]])[0]
        current = features(frame).loc[scored.index].dropna()
        scored = scored.loc[current.index]
        report = check(reference, current, scored["actual"], scored["predicted"], float(champion.tags["holdout_mae"]))
        error.set(report.mae)
        return {"status": "retrain" if report.retrain else "ok", **asdict(report)}

    @app.post("/retrain", dependencies=secured)
    def retrain(request: Request) -> dict:
        if not training.acquire(blocking=False):
            raise HTTPException(409, "Training is already running.")
        try:
            return asdict(train(request.app.state.store.frame(), request.app.state.client))
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem
        finally:
            training.release()

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        return Response(generate_latest(metrics), media_type="text/plain; version=0.0.4")

    @app.get("/replay")
    def replay_results() -> dict:
        path = ROOT / "docs" / "replay.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
