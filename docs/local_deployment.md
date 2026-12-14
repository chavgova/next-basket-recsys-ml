# Local Docker deployment


## Environment profiles

| Environment | Set `RETAILAI_OVERRIDE` to | Purpose and outputs |
| --- | --- | --- |
| Development | `configs/development.yaml` | Default in Docker. Smoke sample under `data/processed/development` and `artifacts/development` |
| Testing | `configs/testing.yaml` | Small, deterministic Compose run with a synthetic data, two training epochs, and isolated volumes |
| Acceptance | `configs/acceptance.yaml` | Full data rehearsal under `data/processed/acceptance` and `artifacts/acceptance` |
| Production-like local run | `configs/base.yaml` | Full data with the project defaults under `data/processed` and `artifacts` |


| Command | What it does |
|---|---|
| `make airflow-up` | Starts Airflow at `http://127.0.0.1:8080` |
| `make airflow-trigger` | Unpauses and triggers the DAG once it appears in Airflow |
| `make compose-up` | Starts the standalone Compose API with `RETAILAI_MODEL_DIR` set |
| `make compose-test` | Runs the isolated data-to-HTTP integration test |
| `make docker-build` and `make docker-run` | Build and run the API without Compose |
| `make compose-down` | Stops the local services and preserves their files |

## Train in Airflow

```sh
export RETAILAI_OVERRIDE=configs/development.yaml
make airflow-up
make airflow-logs
```

## Serve

```sh
ls -d artifacts/development/*/models/*/ # list of model dirs, paste below
read -r -p 'Model directory: ' RETAILAI_MODEL_DIR
export RETAILAI_MODEL_DIR
make compose-up
curl --fail http://127.0.0.1:8000/ready
```


## Test the containers

```sh
make test          # unit and integration 
make compose-test  # Airflow DAG and a real HTTP prediction in containers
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
make kind-down   # Deletes the local kind cluster while preserving model and data files
```

