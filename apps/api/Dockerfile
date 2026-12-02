FROM python:3.12-slim
WORKDIR /app
COPY packages /app/packages
COPY apps /app/apps
RUN python -m pip install --no-cache-dir -e /app/packages/chemops -e /app/packages/trustbioeval -e /app/packages/benchmark_engine -e /app/packages/discovery_engine && python -m pip install --no-cache-dir fastapi uvicorn
EXPOSE 8000
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
