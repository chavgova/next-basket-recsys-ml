FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM python:3.12-slim-bookworm AS runtime
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/app/.retailai \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.retailai/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra api --no-install-project
COPY README.md ./
COPY src/ src/
COPY configs/ configs/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra api --no-editable

EXPOSE 8000
CMD ["uvicorn", "retailai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS airflow
ARG AIRFLOW_VERSION=3.4.0
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra api --extra tracking --no-editable
RUN --mount=type=cache,target=/root/.cache/uv uv venv /opt/airflow-venv && uv pip install --python /opt/airflow-venv/bin/python \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.12.txt" \
    "apache-airflow==${AIRFLOW_VERSION}"
COPY airflow/dags/ airflow/dags/

ENV PATH="/opt/airflow-venv/bin:$PATH" \
    AIRFLOW_HOME=/app/airflow-state \
    AIRFLOW__CORE__DAGS_FOLDER=/app/airflow/dags \
    AIRFLOW__CORE__LOAD_EXAMPLES=False \
    RETAILAI_CLI=/app/.retailai/bin/retailai

EXPOSE 8080
CMD ["airflow", "standalone"]

FROM airflow AS integration
COPY tests/ tests/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --extra api --extra tracking --no-editable

FROM runtime AS api
