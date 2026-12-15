# RetailAI

RetailAI predicts which products a customer will buy in their next basket using historical shopping data.

## System architecture

- Retail dataset [link](https://archive.ics.uci.edu/dataset/502/online+retail+ii) 
- Data ingestion (Polars, fastexcel)
- Data preparation - feature extraction, purchase context
- Candidate generation and labeling - combine purchase history, category preferences, and recent popularity, then label candidates against the next basket (Polars)
- Training and evaluation of XGBoost and Two-tower models (Apache Airflow, XGBoost, PyTorch)
- Experiment tracking (MLflow)
- Online and batch inference - serve predictions over HTTP or score CSV requests into Parquet using the same predictor (FastAPI, Uvicorn, Polars)
- Local deployment - packages the API as a Docker image, runs integration tests in Compose, and serves two replicas in kind (Docker, Docker Compose, Kubernetes, kind).
- Held-out test replay - sending test samples through the Kubernetes Service and scoring the returned baskets against known outcomes (Python, Kubernetes)
- Monitoring and alerts - per-pod API metrics, replica health, and replay scores, dysplayed in shared dashboard (Prometheus, Grafana)
- Automated verification - unit and integration tests (pytest, Docker Compose, GitHub Actions)

## Run the training DAG

Use Python 3.12 and `uv`. Place the extracted Online Retail II workbook at `data/online_retail_II.xlsx`.

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv sync --locked --extra api
make prep_train_eval
```

The DAG prepares a dataset, exports training and validation candidates, trains the configured model, and writes the validation report.

## Demo - predicting on the test set

The demo needs the pinned model bundle, its prepared dataset, and cached MiniLM files. 

1. Start kind with `make kind-up`
2. `make kind-watch` and `make kind-grafana`: [K8s Watch](http://127.0.0.1:8090) and [RetailAI API dashboard](http://127.0.0.1:3000/d/retailai-api)
3. Run `make kind-replay REPLAY_LIMIT=200 REPLAY_DELAY=0.25` 
4. Run `make kind-replay-stop` to remove the pod


[Features](docs/features.md) | [Data and models](docs/models.md) | [Local deployment and command reference](docs/local_deployment.md)
