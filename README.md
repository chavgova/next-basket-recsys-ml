# RetailAI

RetailAI predicts what products a customer would buy in their next bascket based on historical shopping data. 

## Run locally

Run these commands from the repository root with Python 3.12 and uv.

```sh
uv sync --locked --extra api
uv run retailai prepare
uv run retailai evaluate
uv run --extra api uvicorn retailai.api.app:app
```

Put the data at `data/online_retail_II.xlsx`. Omit `--offline` to download it from UCI. Add `--override configs/development.yaml` before a CLI command for a seeded smoke sample. Set `RETAILAI_OVERRIDE=configs/development.yaml` for the matching HTTP profile. [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail)

```sh
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"customer_id":"17850","top_k":10}'
uv run retailai predict-batch tests/fixtures/batch_requests.csv artifacts/predictions.parquet --top-k 5
```

Data preparation caches the pinned CPU MiniLM export on its first run. Subsequent runs can use `prepare --offline` once the workbook and model are cached. 

The batch CSV accepts `customer_id` and an optional `anchor_timestamp` in ISO format. HTTP uses the same fields and defaults to the customer's last checkout. `retailai ingest` writes standardized raw Parquet independently. Select a prepared version with `--run-id` or, for HTTP, `RETAILAI_RUN_ID`.

## Airflow

```sh
uv venv .airflow/venv --python 3.12 --seed
.airflow/venv/bin/python -m pip install 'apache-airflow==3.4.0' \
  --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt'
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export RETAILAI_CLI="$PWD/.venv/bin/retailai"
export RETAILAI_OFFLINE=1
export RETAILAI_OVERRIDE=configs/development.yaml
.airflow/venv/bin/airflow db migrate
.airflow/venv/bin/airflow dags test retailai_prepare_data
```

## Checks

```sh
uv run ruff check src tests airflow
uv run mypy
uv run --extra api pytest --cov=retailai --cov-fail-under=80
```

[Data info](docs/dataset_info.md) | [Evaluation protocol](docs/evaluation_protocol.md) | [Architecture](docs/architecture.md)
