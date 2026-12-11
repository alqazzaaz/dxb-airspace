FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" && useradd --create-home --uid 1000 app

USER app
ENV DATA_DIR=/data
CMD ["airspace-collector"]
