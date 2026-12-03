FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

# Non-editable installs from declared package metadata plus the pins in environment.lock.
# Test and dataset material is excluded by .dockerignore, never copied into the image.
COPY packages /app/packages
RUN python -m pip install --no-cache-dir \
      ./packages/chemops \
      ./packages/trustbioeval \
      ./packages/benchmark_engine \
      ./packages/discovery_engine \
      fastapi==0.165.0 \
      pydantic==2.14.4 \
      uvicorn==0.54.0 \
    && rm -rf /app/packages

COPY --chown=appuser:appuser apps /app/apps
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
