# RetailAI

RetailAI predicts what products a customer would buy in their next bascket based on historical shopping data. 

## Preparing data locally

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv sync --locked --extra api
RUN_ID=$(uv run --locked retailai prepare)
uv run --locked retailai export-supervised train --run-id "$RUN_ID"
uv run --locked retailai export-supervised validation --run-id "$RUN_ID"
MODEL_DIR=$(uv run --locked retailai train --run-id "$RUN_ID")
```


Export defaults to the current prepared run. To select a version, pass `--run-id RUN_ID`. Exporting the same split again with identical settings reuses its result. Generate test data separately with `uv run --locked retailai export-supervised test --run-id RUN_ID` after model selection.

## Airflow DAG

Airflow runs in its own environment and invokes the project CLI from `.retailai`.

```sh
uv venv .airflow/venv --python 3.12 --seed
.airflow/venv/bin/python -m pip install 'apache-airflow==3.4.0' \
  --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt'
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export RETAILAI_OVERRIDE=configs/development.yaml
.airflow/venv/bin/airflow db migrate
.airflow/venv/bin/airflow dags test retailai_prepare_data
```

The DAG is defined in `airflow/dags/prepare_data_and_train.py` and keeps the ID `retailai_prepare_data`. It prepares a dataset version, exports train and validation data for that run ID, and trains the configured model after the train export. The training task returns the model bundle path. Unset `RETAILAI_OVERRIDE` for the full workbook. Set `RETAILAI_OFFLINE=1` when the active profile has a cached workbook and MiniLM files.

## Artifacts


| Path | What it shows |
| --- | --- |
| `data/processed/runs/RUN_ID/cleaning.json` | Row removals and retained invoices |
| `data/processed/runs/RUN_ID/structure.json` | Events and context counts by split |
| `data/processed/runs/RUN_ID/feature_clusters.json` | Saved feature transforms and centroids when clustering is enabled |
| `artifacts/RUN_ID/supervised/SPLIT/manifest.json` | Export row counts, feature order, and candidate coverage |
| `artifacts/RUN_ID/supervised/SPLIT/contexts.parquet` | Every eligible context and its full target basket |
| `artifacts/RUN_ID/supervised/SPLIT/pairs/*.parquet` | Monthly files containing candidate SKUs, labels, and point-in-time features |
| `artifacts/RUN_ID/models/xgboost/` | Saved model and manifest with dataset, inputs, and prediction settings |

```sh
uv run --locked python -m json.tool artifacts/RUN_ID/supervised/validation/manifest.json
uv run --locked python -c "import polars as pl; print(pl.scan_parquet('artifacts/RUN_ID/supervised/validation/pairs/*.parquet').group_by('label').len().collect())"
```

## Run predictions

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv run --locked retailai predict-batch requests.csv predictions.parquet --model-dir "$MODEL_DIR"
RETAILAI_MODEL_DIR="$MODEL_DIR" uv run --locked --extra api uvicorn retailai.api.app:app
```


## Run tests and checks

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv sync --locked --extra api
make test
uv run --locked --extra api ruff check src tests airflow
uv run --locked --extra api mypy
```

[Features](docs/features.md) | [Evaluation protocol](docs/evaluation_protocol.md) | [Architecture](docs/architecture.md)
