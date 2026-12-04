# RetailAI

RetailAI predicts what products a customer would buy in their next bascket based on historical shopping data. 

## Preparing data locally

```sh
uv sync --locked
uv run --locked retailai prepare
uv run --locked retailai export-supervised train
uv run --locked retailai export-supervised validation
```


Export defaults to the current prepared run. To select a version, pass `--run-id RUN_ID`. Exporting the same split again with identical settings reuses its result. Generate test data separately with `uv run --locked retailai export-supervised test --run-id RUN_ID` after model selection.

## Airflow DAG

The orchestrator in a separate environment

```sh
uv venv .airflow/venv --python 3.12 --seed
.airflow/venv/bin/python -m pip install 'apache-airflow==3.4.0' \
  --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt'
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export RETAILAI_CLI="$PWD/.venv/bin/retailai"
export RETAILAI_OVERRIDE=configs/development.yaml
.airflow/venv/bin/airflow db migrate
.airflow/venv/bin/airflow dags test retailai_prepare_data
```

Airflow DAG prepares a version and exports train and validation data for that exact run ID. `RETAILAI_OVERRIDE` needs to be unset for the full workbook. Set `RETAILAI_OFFLINE=1` when the active profile has a cached workbook and MiniLM files. The production training and batch inference pipelines are planned for Dagster.

## Artifacts


| Path | What it shows |
| --- | --- |
| `data/processed/runs/RUN_ID/cleaning.json` | Row removals and retained invoices |
| `data/processed/runs/RUN_ID/structure.json` | Events and context counts by split |
| `data/processed/runs/RUN_ID/feature_clusters.json` | Saved feature transforms and centroids when clustering is enabled |
| `artifacts/RUN_ID/supervised/SPLIT/manifest.json` | Export row counts, feature order, and candidate coverage |
| `artifacts/RUN_ID/supervised/SPLIT/contexts.parquet` | Every eligible context and its full target basket |
| `artifacts/RUN_ID/supervised/SPLIT/pairs/*.parquet` | Monthly files containing candidate SKUs, labels, and point-in-time features |

```sh
uv run --locked python -m json.tool artifacts/RUN_ID/supervised/validation/manifest.json
uv run --locked python -c "import polars as pl; print(pl.scan_parquet('artifacts/RUN_ID/supervised/validation/pairs/*.parquet').group_by('label').len().collect())"
```

## Run the frequency baselines and API

```sh
uv run --locked retailai evaluate --run-id RUN_ID
uv run --locked retailai predict-batch requests.csv predictions.parquet --run-id RUN_ID
RETAILAI_RUN_ID=RUN_ID uv run --locked --extra api uvicorn retailai.api.app:app
```

The API has `GET /health`, `GET /ready`, and `POST /predict`.

```sh
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"customer_id":"17850","top_k":10}'
```

## Run tests and checks

```sh
uv sync --locked --extra api
make test
uv run --locked --extra api ruff check src tests airflow
uv run --locked --extra api mypy
```

[Data info](docs/dataset_info.md) · [Features](docs/features.md) · [Evaluation protocol](docs/evaluation_protocol.md) · [Architecture](docs/architecture.md)
