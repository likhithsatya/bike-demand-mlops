import pytest
from fastapi.testclient import TestClient

from demand.api import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory, frame):
    with TestClient(create_app(tmp_path_factory.mktemp("api"), frame.loc[:"2011-12-31"])) as client:
        yield client


def conditions(frame, day):
    row = frame.loc[day]
    return {"day": day, **{k: row[k].item() if hasattr(row[k], "item") else row[k] for k in row.index if k != "cnt"}}


def test_life_of_a_model(client, frame):
    """Serve January 2012, learn what really happened, notice the error, retrain."""
    assert client.get("/health").json() == {"status": "ok", "version": 1}
    assert client.get("/monitor").json()["status"] == "waiting"
    for day in frame.loc["2012-01"].index.strftime("%Y-%m-%d"):
        body = conditions(frame, day)
        assert client.post("/predict", json=body).json()["rentals"] >= 0
        assert client.post("/observed", json={**body, "cnt": int(frame.loc[day, "cnt"])}).status_code == 201
    report = client.get("/monitor").json()
    assert report["status"] == "retrain" and report["mae"] > report["expected_mae"]
    assert client.post("/retrain").json()["version"] == 2
    assert len(client.get("/model").json()) == 2
    metrics = client.get("/metrics").text
    assert 'forecasts_total{version="1"} 31.0' in metrics and "model_mae" in metrics


def test_refusals(client, frame, monkeypatch):
    body = conditions(frame, "2011-06-01")
    assert client.post("/observed", json={**body, "cnt": 5}).status_code == 409
    assert client.post("/predict", json={**body, "hum": 400}).status_code == 422
    assert client.post("/predict", json={**body, "day": "2030-01-01"}).status_code == 422
    monkeypatch.setenv("DEMAND_API_KEY", "k")
    assert client.post("/retrain").status_code == 401
    assert client.get("/health").status_code == 200


def test_page_and_replay(client):
    assert "What retraining is worth" in client.get("/").text
    assert set(client.get("/replay").json()) == {"never", "when error rises", "every month"}
