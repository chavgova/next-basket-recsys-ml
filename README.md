# RetailAI

RetailAI predicts what products a customer would buy in their next bascket based on historical shopping data. 

## Preparing data locally

Place the extracted Online Retail II workbook at `data/online_retail_II.xlsx`.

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

Run the `prep_train_eval` DAG on the full workbook with `env -u RETAILAI_OVERRIDE make prep_train_eval`. The two-tower model is selected in `configs/base.yaml`. To use the development profile, run `RETAILAI_OVERRIDE=configs/development.yaml make prep_train_eval`. Setting `RETAILAI_OFFLINE=1` uses cached MiniLM files during preparation.

The DAG in `airflow/dags/prep_train_eval.py` prepares a new dataset run, exports train and validation data, trains the configured model, and evaluates it on validation. The evaluation task returns the report path. For two-tower runs, open `artifacts/RUN_ID/models/two_tower_nn/evaluation_validation.json` and `training_curves.png` in the same folder. The development profile writes under `artifacts/development/RUN_ID/`.

## Artifacts

The `model_type` setting in `configs/base.yaml` selects the model for `make prep_train_eval` and `retailai train`. With `TwoTowerNN` selected, set the epoch count and batch size under `twotowernn` in the active YAML profile. To train on an existing train and validation export, run `uv run --locked retailai train --run-id "$RUN_ID"`.

## MLflow experiment tracking

Run `make mlflow-ui` from the project root and open [MLflow](http://127.0.0.1:5000).

```sh
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make prep_train_eval
```

### XGBoost and two-tower validation comparison

Both models trained on the same data exports with 71 features and used the same candidate pool for all 1208 validation baskets. Both predicted up to 15 products per basket. The candidate pool contained 67.40% of actual next-basket items for both models.

| Validation metric | XGBoost | Two-tower |
| --- | ---: | ---: |
| Recall@15 | 21.96% | **23.58%** |
| Precision@15 | 17.11% | **17.81%** |
| Hit rate@15 | 71.19% | **71.77%** |
| Jaccard@15 | 9.07% | **9.62%** |
| Exact match@15 | 0.00% | 0.00% |


## Run predictions

The default serving bundle is the 71-feature two-tower checkpoint from the MLflow comparison above. 

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv run --locked retailai predict-batch requests.csv predictions.parquet
uv run --locked --extra api uvicorn retailai.api.app:app
```


## Run tests and checks

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv sync --locked --extra api --extra tracking
make test
uv run --locked --extra api --extra tracking ruff check src tests airflow
uv run --locked --extra api --extra tracking mypy
```

[Features](docs/features.md) | [Evaluation protocol](docs/evaluation_protocol.md) | [Architecture](docs/architecture.md) | [Local Docker deployment](docs/local_deployment.md)
