# Bike Demand MLOps

Forecasts daily bike rentals, notices when the model goes stale, and retrains it. The point is the lifecycle around the model: data checks, tracking, a registry, a promotion gate, serving, monitoring and retraining.

**Stack:** Python, scikit-learn, MLflow, FastAPI, Prometheus metrics, SQLite, Docker

![Forecast form and a chart of monthly error with and without retraining](docs/dashboard.png)

## Why this data

Washington DC's bike-share rentals grew by about two thirds from 2011 to 2012. A model trained on 2011 really does go out of date in 2012, so drift here is real, not simulated.

## The result

`python -m demand.replay` trains on 2011, then lives through 2012 month by month. Each month is forecast before its data is used for anything else.

| Policy | Average error, rentals a day | Training runs | Models promoted |
| --- | --- | --- | --- |
| Never retrain | 1,821 | 0 | 0 |
| **Retrain when error rises** | **919** | **3** | **2** |
| Retrain every month | 937 | 12 | 6 |
| No model: repeat last week | 1,111 | | |

- Monitoring cut the error in half, with a quarter of the training runs of a monthly schedule.
- Without retraining, the model was worse than no model at all.
- In January and February, before the first promotion, repeating last week beat the model. One year of history was not enough to learn growth.

## How it works

```mermaid
flowchart LR
    D[Daily data] --> C[Checks<br/>data.py]
    C --> T[Train 3 candidates<br/>train.py]
    T --> M[(MLflow<br/>runs, registry)]
    M --> G{Better than the<br/>current model and<br/>last week?}
    G -- yes --> S[Serve<br/>api.py]
    G -- no --> K[Keep the current one]
    S --> W[Monitor<br/>monitor.py]
    W -- error too high --> T
```

- **No leaks.** Forecasts are made two days ahead, so features use rentals only up to two days before. A test changes later rentals and proves the features don't move. `casual` and `registered` are dropped, because they add up to the answer.
- **Honest selection.** Candidates are compared with time-ordered cross-validation. The last 28 days are kept apart to judge the winner.
- **A gate, not a deploy button.** A new model serves only if it beats the current model and a simple baseline.
- **Drift warns, error decides.** Input drift (PSI) showed up in every month of 2012, because seasons change inputs too. Retraining on drift alone would never stop, so only rising error triggers it.

## Run it

```bash
git clone https://github.com/likhithsatya/bike-demand-mlops.git
cd bike-demand-mlops
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn demand.api:app
```

The first start trains a model, which takes a few seconds. Then open http://127.0.0.1:8000. API docs are at `/docs`.

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Forecast a day and log it |
| `POST /observed` | Record what really happened |
| `GET /monitor` | Drift and error over the last 28 scored days |
| `POST /retrain` | Train, judge, and promote if better |
| `GET /model` | Every version and which one serves |
| `GET /metrics` | Prometheus metrics |

Automate the loop with any scheduler: `python -m demand.cycle http://127.0.0.1:8000` checks the service and retrains it only if needed.

Browse the experiments with `mlflow ui --backend-store-uri sqlite:///state/mlflow.db`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest && ruff check .
```

One test runs the full life of a model through the API: serve January 2012, record what happened, notice the error, retrain.

## Limits

- The data is daily and covers one city and two years. Results elsewhere will differ.
- Weather inputs are the real values for that day. A live system would use a forecast, which adds error.
- Retraining judges a new model on 28 days, so one unusual month can mislead the gate.
- MLflow and forecasts use local SQLite files. Several servers would need a shared MLflow server and database.

## Credits

Data: Fanaee-T and Gama, [Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), in the daily form published with Christoph Molnar's [Interpretable Machine Learning](https://github.com/christophM/interpretable-ml-book). Code license: [MIT](LICENSE).
