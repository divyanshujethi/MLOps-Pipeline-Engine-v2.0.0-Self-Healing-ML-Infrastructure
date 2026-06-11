FROM python:3.11-slim

LABEL maintainer="ml-platform@example.com"
LABEL description="MLOps Pipeline Engine - Continuous Training, Deployment & Monitoring"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive
ENV MLFLOW_TRACKING_URI=http://mlflow:5000

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /data /models /logs

EXPOSE 8080
EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

CMD ["uvicorn", "serving.serving_api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4", "--log-level", "info"]
