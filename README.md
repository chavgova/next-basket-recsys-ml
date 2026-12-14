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
uv run --locked retailai evaluate --model-dir "$MODEL_DIR"
```


Export defaults to the current prepared run. To select a version, pass `--run-id RUN_ID`. Exporting the same split again with identical settings reuses its result. Generate test data separately with `uv run --locked retailai export-supervised test --run-id RUN_ID` after model selection.

## Airflow DAG

Airflow runs in its own environment and invokes the project CLI from `.retailai`. On the first run, the Make target installs Airflow into `.airflow/venv` and initializes its local database. Install the project dependencies with `uv sync --locked --extra api` using the project environment setup above.

Run the `prep_train_eval` DAG on the full workbook with `env -u RETAILAI_OVERRIDE make prep_train_eval`. The two-tower model is selected in `configs/base.yaml`. To use the development profile, run `RETAILAI_OVERRIDE=configs/development.yaml make prep_train_eval`. Set `RETAILAI_OFFLINE=1` when the active profile has a cached workbook and MiniLM files.

The DAG in `airflow/dags/prep_train_eval.py` prepares a new dataset run, exports train and validation data, trains the configured model, and evaluates it on validation. The evaluation task returns the report path. For two-tower runs, open `artifacts/RUN_ID/models/two_tower_nn/evaluation_validation.json` and `training_curves.png` in the same folder. The development profile writes under `artifacts/development/RUN_ID/`.

## Artifacts

The `model_type` setting in `configs/base.yaml` selects the model for `make prep_train_eval` and `retailai train`. With `TwoTowerNN` selected, set the epoch count and batch size under `twotowernn` in the active YAML profile. To train on an existing train and validation export, run `uv run --locked retailai train --run-id "$RUN_ID"`.


| Path | What it shows |
| --- | --- |
| `data/processed/runs/RUN_ID/cleaning.json` | Row removals and retained invoices |
| `data/processed/runs/RUN_ID/structure.json` | Events and context counts by split |
| `data/processed/runs/RUN_ID/feature_clusters.json` | Saved feature transforms and centroids when clustering is enabled |
| `artifacts/RUN_ID/supervised/SPLIT/manifest.json` | Export row counts, feature order, and candidate coverage |
| `artifacts/RUN_ID/supervised/SPLIT/contexts.parquet` | Every eligible context and its full target basket |
| `artifacts/RUN_ID/supervised/SPLIT/pairs/*.parquet` | Monthly files containing candidate SKUs, labels, and point-in-time features |
| `artifacts/RUN_ID/models/xgboost/` | Saved model and manifest with dataset, inputs, and prediction settings |
| `artifacts/RUN_ID/models/xgboost/evaluation_validation.json` | Basket metrics and candidate-generation statistics |
| `artifacts/RUN_ID/models/two_tower_nn/` | PyTorch weights, preprocessing, basket evaluation, and epoch curves in `training_curves.png` and `training_history.json` |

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

[Features](docs/features.md) | [Evaluation protocol](docs/evaluation_protocol.md) | [Architecture](docs/architecture.md) | [Local Docker deployment](docs/local_deployment.md)
