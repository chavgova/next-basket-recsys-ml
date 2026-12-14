export UV_PROJECT_ENVIRONMENT := .retailai

AIRFLOW ?= .airflow/venv/bin/airflow
AIRFLOW_VERSION := 3.4.0
AIRFLOW_CONSTRAINTS := https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-3.12.txt
COMPOSE = docker compose
TEST_COMPOSE = $(COMPOSE) -f compose.test.yaml

.PHONY: test prep_train_eval
test:
	env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --extra api python -m pytest -p pytest_cov tests --cov=src/retailai --cov-report=term-missing --cov-fail-under=80

.PHONY: docker-build docker-run compose-up compose-down compose-test airflow-up airflow-trigger airflow-logs check-model-dir
docker-build:
	docker build --target api -t retailai:api .

check-model-dir:
	@case "$$RETAILAI_MODEL_DIR" in \
		artifacts/*|./artifacts/*) ;; \
		*) echo 'Set RETAILAI_MODEL_DIR to a repo-relative model directory under artifacts/.' >&2; exit 1 ;; \
	esac
	@test -f "$$RETAILAI_MODEL_DIR/manifest.json" || { \
		printf 'Model manifest missing: %s/manifest.json\n' "$$RETAILAI_MODEL_DIR" >&2; exit 1; \
	}

docker-run: check-model-dir
	docker run --rm --user "$${RETAILAI_CONTAINER_USER:-0:0}" -p 127.0.0.1:8000:8000 \
		-e RETAILAI_MODEL_DIR -e RETAILAI_OVERRIDE="$${RETAILAI_OVERRIDE:-configs/development.yaml}" \
		-v "$(CURDIR)/data:/app/data:ro" -v "$(CURDIR)/artifacts:/app/artifacts:ro" retailai:api

compose-up: check-model-dir
	$(COMPOSE) up --build --wait api
	$(COMPOSE) up -d grafana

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
monitoring-up: compose-up
