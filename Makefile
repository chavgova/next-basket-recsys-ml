export UV_PROJECT_ENVIRONMENT := .retailai

AIRFLOW ?= .airflow/venv/bin/airflow
AIRFLOW_VERSION := 3.4.0
AIRFLOW_CONSTRAINTS := https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-3.12.txt
COMPOSE = docker compose
TEST_COMPOSE = $(COMPOSE) -f compose.test.yaml

.PHONY: test prep_train_eval mlflow-ui
test:
	env -u PYTHONPATH -u MLFLOW_TRACKING_URI PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --extra api --extra tracking python -m pytest -p pytest_cov tests --cov=src/retailai --cov-report=term-missing --cov-fail-under=80

mlflow-ui:
	mkdir -p artifacts/mlflow
	MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 uv run --locked --extra api --extra tracking \
		mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
		--backend-store-uri sqlite:///artifacts/mlflow/tracking.db --artifacts-destination artifacts/mlflow/files

.PHONY: docker-build docker-run compose-up compose-down compose-test airflow-up airflow-trigger airflow-logs check-model-dir
docker-build:
	docker build --target api -t retailai:api .

check-model-dir:
	@case "$$RETAILAI_MODEL_DIR" in \
		'') exit 0 ;; \
		artifacts/*|./artifacts/*) ;; \
		*) echo 'Set RETAILAI_MODEL_DIR to a repo-relative model directory under artifacts/.' >&2; exit 1 ;; \
	esac; \
	test -f "$$RETAILAI_MODEL_DIR/manifest.json" || { \
		printf 'Model manifest missing: %s/manifest.json\n' "$$RETAILAI_MODEL_DIR" >&2; exit 1; \
	}

docker-run: check-model-dir
	docker run --rm --user "$${RETAILAI_CONTAINER_USER:-0:0}" -p 127.0.0.1:8000:8000 \
		-e RETAILAI_MODEL_DIR -e RETAILAI_OVERRIDE \
		-v "$(CURDIR)/data:/app/data:ro" -v "$(CURDIR)/artifacts:/app/artifacts:ro" retailai:api

compose-up: check-model-dir
	$(COMPOSE) up --build --wait api

compose-down:
	$(COMPOSE) down

compose-test:
	@trap '$(TEST_COMPOSE) down --volumes' EXIT; $(TEST_COMPOSE) run --build --rm tests

airflow-up:
	mkdir -p data artifacts .airflow/docker
	$(COMPOSE) up -d --build airflow

airflow-trigger:
	$(COMPOSE) exec -T airflow airflow dags unpause prep_train_eval
	$(COMPOSE) exec -T airflow airflow dags trigger prep_train_eval

airflow-logs:
	$(COMPOSE) logs --follow airflow

prep_train_eval: export AIRFLOW_HOME = $(CURDIR)/.airflow
prep_train_eval: export AIRFLOW__CORE__DAGS_FOLDER = $(CURDIR)/airflow/dags
prep_train_eval: export AIRFLOW__CORE__LOAD_EXAMPLES = False
prep_train_eval:
	@if [ -n "$${RETAILAI_OVERRIDE:-}" ] && [ ! -f "$$RETAILAI_OVERRIDE" ]; then \
		printf 'Config override not found: %s\nUse env -u RETAILAI_OVERRIDE make prep_train_eval to run with configs/base.yaml.\n' "$$RETAILAI_OVERRIDE" >&2; \
		exit 1; \
	fi
	$(AIRFLOW) db migrate
	$(AIRFLOW) dags test prep_train_eval

ifeq ($(AIRFLOW),.airflow/venv/bin/airflow)
prep_train_eval: .airflow/venv/bin/airflow
endif

.airflow/venv/bin/airflow:
	test -x .airflow/venv/bin/python || uv venv .airflow/venv --python 3.12
	uv pip install --python .airflow/venv/bin/python --constraint "$(AIRFLOW_CONSTRAINTS)" "apache-airflow==$(AIRFLOW_VERSION)"

.PHONY: monitoring-up
monitoring-up:
	$(KIND_KUBECTL) apply -k monitoring
	$(KIND_KUBECTL) rollout status deployment/kube-state-metrics --timeout=180s
	$(KIND_KUBECTL) rollout status deployment/prometheus --timeout=300s
	$(KIND_KUBECTL) rollout status deployment/grafana --timeout=300s

KIND_CLUSTER ?= retailai
KIND_KUBECONFIG := $(CURDIR)/.kind/kubeconfig
KIND ?= kind
KUBECTL ?= kubectl
KIND_KUBECTL = $(KUBECTL) --kubeconfig "$(KIND_KUBECONFIG)" --context kind-$(KIND_CLUSTER)
KIND_REPLICAS ?= 2
KIND_WATCH_PORT ?= 8090
REPLAY_LIMIT ?= 0
REPLAY_DELAY ?= 0.25

.PHONY: kind-up kind-status kind-forward kind-watch kind-test kind-scale kind-down kind-grafana kind-prometheus
.PHONY: kind-replay kind-replay-logs kind-replay-stop
kind-up: check-model-dir
	$(MAKE) docker-build
	mkdir -p .kind
	sed 's|RETAILAI_ROOT|$(CURDIR)|g' deployment/kind/cluster.yaml > .kind/cluster.yaml
	@if ! $(KIND) get clusters | grep -Fxq "$(KIND_CLUSTER)"; then \
		$(KIND) create cluster --name "$(KIND_CLUSTER)" --kubeconfig "$(KIND_KUBECONFIG)" --config .kind/cluster.yaml --wait 120s; \
	fi
	$(KIND) load docker-image retailai:api --name "$(KIND_CLUSTER)"
	$(KIND_KUBECTL) apply -f deployment/kind/service.yaml
	sed 's/^  replicas: .*/  replicas: $(KIND_REPLICAS)/' deployment/kind/api.yaml | $(KIND_KUBECTL) set env --local -f - \
		RETAILAI_MODEL_DIR="$$RETAILAI_MODEL_DIR" RETAILAI_OVERRIDE="$$RETAILAI_OVERRIDE" -o yaml > .kind/api.yaml
	$(KIND_KUBECTL) apply -f .kind/api.yaml
	$(KIND_KUBECTL) rollout restart deployment/retailai-api
	$(MAKE) monitoring-up
	$(KIND_KUBECTL) rollout status deployment/retailai-api --timeout=180s

kind-status:
	$(KIND_KUBECTL) get deployment,pods,service

kind-forward:
	$(KIND_KUBECTL) port-forward service/retailai-api 8001:8000

kind-grafana:
	$(KIND_KUBECTL) port-forward service/grafana 3000:3000

kind-prometheus:
	$(KIND_KUBECTL) port-forward service/prometheus 9090:9090

kind-watch:
	KUBECONFIG="$(KIND_KUBECONFIG)" python3 docs/k8s-watch/server.py --port "$(KIND_WATCH_PORT)"

kind-test:
	python3 tests/kind/restart.py $(KIND_KUBECTL)

kind-replay:
	$(KIND_KUBECTL) rollout status deployment/retailai-api --timeout=180s
	@set -e; \
	model_dir=$$($(KIND_KUBECTL) get deployment retailai-api -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="RETAILAI_MODEL_DIR")].value}'); \
	override=$$($(KIND_KUBECTL) get deployment retailai-api -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="RETAILAI_OVERRIDE")].value}'); \
	$(KIND_KUBECTL) set env --local -f deployment/kind/replay.yaml \
		RETAILAI_MODEL_DIR="$$model_dir" RETAILAI_OVERRIDE="$$override" \
		REPLAY_LIMIT="$(REPLAY_LIMIT)" REPLAY_DELAY="$(REPLAY_DELAY)" -o yaml | $(KIND_KUBECTL) create -f -

kind-replay-logs:
	$(KIND_KUBECTL) logs -f pod/retailai-replay

kind-replay-stop:
	$(KIND_KUBECTL) delete pod retailai-replay --ignore-not-found

kind-scale:
	$(KIND_KUBECTL) scale deployment/retailai-api --replicas=$(KIND_REPLICAS)
	$(KIND_KUBECTL) rollout status deployment/retailai-api --timeout=180s

kind-down:
	$(KIND) delete cluster --name "$(KIND_CLUSTER)" --kubeconfig "$(KIND_KUBECONFIG)"
