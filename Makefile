export UV_PROJECT_ENVIRONMENT := .retailai

AIRFLOW ?= .airflow/venv/bin/airflow
AIRFLOW_VERSION := 3.4.0
AIRFLOW_CONSTRAINTS := https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-3.12.txt

.PHONY: test prep_train_eval
test:
	env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --extra api python -m pytest -p pytest_cov tests --cov=src/retailai --cov-report=term-missing --cov-fail-under=80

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
