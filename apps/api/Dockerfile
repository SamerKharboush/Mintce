FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AI_DISCOVERY_REPO_ROOT=/app

WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
RUN mkdir -p /data && chown appuser:appuser /data

# Non-editable installs from declared package metadata plus the pins in environment.lock.
# Tests are excluded by .dockerignore; the synthetic fixture is copied explicitly below.
COPY packages /app/packages
RUN python -m pip install --no-cache-dir \
      ./packages/chemops \
      ./packages/trustbioeval \
      ./packages/benchmark_engine \
      ./packages/discovery_engine \
      fastapi==0.165.0 \
      pydantic==2.14.4 \
      uvicorn==0.54.0 \
      sqlalchemy==2.1.9 \
    && rm -rf /app/packages

COPY --chown=appuser:appuser apps /app/apps
COPY --chown=appuser:appuser datasets/fixtures /app/datasets/fixtures
COPY --chown=appuser:appuser configs/datasets /app/configs/datasets
COPY --chown=appuser:appuser params.yaml /app/params.yaml
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
