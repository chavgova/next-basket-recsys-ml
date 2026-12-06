export UV_PROJECT_ENVIRONMENT := .retailai

.PHONY: test
test:
	env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --extra api python -m pytest -p pytest_cov tests --cov=src/retailai --cov-report=term-missing --cov-fail-under=80
