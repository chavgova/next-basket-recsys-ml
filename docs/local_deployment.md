# Local deployment and commands


| Environment | Set `RETAILAI_OVERRIDE` to | Purpose and outputs |
| --- | --- | --- |
| Development | `configs/development.yaml` | Default for Compose Airflow. Smoke sample under `data/processed/development` and `artifacts/development` |
| Testing | `configs/testing.yaml` | Small, deterministic Compose run with synthetic data, two training epochs, and isolated volumes |
| Acceptance | `configs/acceptance.yaml` | Full data rehearsal under `data/processed/acceptance` and `artifacts/acceptance` |
| Production-like local run | Leave unset for the base configuration | Full data with the project defaults under `data/processed` and `artifacts` |


| Command | What it does |
|---|---|
| `make airflow-up` | Starts Airflow at `http://127.0.0.1:8080` |
| `make airflow-trigger` | Unpauses and triggers the DAG once it appears in Airflow |
| `make compose-up` | Starts the Compose API with the configured two-tower bundle |
| `make compose-test` | Runs the isolated data-to-HTTP integration test |
| `make docker-build` and `make docker-run` | Build and run the API without Compose |
| `make compose-down` | Stops the local services and preserves their files |

## Train in Airflow

From the project root, use Python 3.12 and `uv`. Place the extracted workbook at `data/online_retail_II.xlsx`.

```sh
export UV_PROJECT_ENVIRONMENT=.retailai
uv sync --locked --extra api
make prep_train_eval
```

`make prep_train_eval` installs the separate local Airflow environment on first use and runs the DAG once. Set `RETAILAI_OVERRIDE=configs/development.yaml` for a smaller run, or `RETAILAI_OFFLINE=1` to require cached MiniLM files. The DAG prepares the dataset, exports train and validation candidates, trains the configured model, and prints the validation report path.


To run the persistent Airflow service in Docker Compose:

```sh
make airflow-up
make airflow-trigger
make airflow-logs
```

Wait for the DAG [Airflow](http://127.0.0.1:8080) before triggering it. Compose Airflow uses the development profile by default.

### Run the pipeline directly

```sh
RUN_ID=$(uv run --locked retailai prepare)
uv run --locked retailai export-supervised train --run-id "$RUN_ID"
uv run --locked retailai export-supervised validation --run-id "$RUN_ID"
MODEL_DIR=$(uv run --locked retailai train --run-id "$RUN_ID")
uv run --locked retailai evaluate --model-dir "$MODEL_DIR"
```

### Track runs with MLflow

Run `make mlflow-ui` in one terminal and open [MLflow](http://127.0.0.1:5000). To log a DAG run, use a second terminal:

```sh
UV_PROJECT_ENVIRONMENT=.retailai uv sync --locked --extra api --extra tracking
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make prep_train_eval
```

## Serve

The API uses the full-data two-tower checkpoint pinned in `configs/base.yaml`. The containers mount `artifacts/` and `data/` from the host, so the model bundle, prepared dataset run, and cached MiniLM files must be present locally.

```sh
unset RETAILAI_OVERRIDE RETAILAI_MODEL_DIR
make compose-up
curl --fail http://127.0.0.1:8000/ready
```

To serve a newly trained bundle, set `RETAILAI_MODEL_DIR` to its repository-relative model directory under `artifacts/` before starting Docker, Compose or kind. 

For plain Docker, run `make docker-build` followed by `make docker-run`. To serve or score locally from the pinned bundle:

```sh
uv run --locked --extra api uvicorn retailai.api.app:app
uv run --locked retailai predict-batch requests.csv predictions.parquet
```

For batch overrides, pass `--model-dir` to `predict-batch` and `--override` before the subcommand if needed. Stop Compose services with `make compose-down`.

## Test the containers

```sh
make test          # unit and integration 
make compose-test  # Airflow DAG and a real HTTP prediction in containers
uv run --locked --extra api --extra tracking ruff check src tests airflow
uv run --locked --extra api --extra tracking mypy
```

## Deploy the API to kind


```sh
make kind-up     # Creates the cluster and deploy two API pods with monitoring
make kind-status   # Checks replica count and readiness
make kind-grafana   # http://127.0.0.1:3000/d/retailai-api
make kind-prometheus  # http://127.0.0.1:9090/targets
make kind-test     # Check HTTP, replace one pod, and verify the same bundle and prediction
make kind-forward  # Forward the Service to http://127.0.0.1:8001 
make kind-watch  #  K8s Watch at http://127.0.0.1:8090 
make kind-scale KIND_REPLICAS=1  # Changes the number of API replicas
make kind-down   # Deletes the local kind cluster while preserving model and data files
```

`make kind-up` also applies monitoring. Run `make monitoring-up` to apply monitoring changes to an existing cluster.

## Replay held-out baskets in kind

1. Start kind with `make kind-up`
2. `make kind-watch` and `make kind-grafana`: [K8s Watch](http://127.0.0.1:8090) and [RetailAI API dashboard](http://127.0.0.1:3000/d/retailai-api)
3. Run `make kind-replay REPLAY_LIMIT=200 REPLAY_DELAY=0.25` 
4. Run `make kind-replay-stop` to remove the pod

