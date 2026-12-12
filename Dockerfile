FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN useradd --create-home --uid 1000 app
ENV DATA_DIR=/data

# training, promotion gate, daily monitoring (xgboost, mlflow, pyproj, h3)
FROM base AS jobs
RUN pip install --no-cache-dir ".[ml,geo]"
USER app
ENV MLFLOW_TRACKING_URI=sqlite:////data/mlflow/mlflow.db MLFLOW_DISABLE_AGENT_HINT=1 GIT_PYTHON_REFRESH=quiet
CMD ["python", "-m", "airspace.pipeline", "--help"]

# collector, archive importer, API + map (small image). Last stage = default target.
FROM base AS app
# xgboost-cpu: same xgboost version without the GPU libraries (~5 MB instead of ~57 MB), for live predictions
RUN pip install --no-cache-dir ".[api]" "xgboost-cpu==3.4.1"
USER app
CMD ["airspace-collector"]
