<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/MLOps-Pipeline-v2.0.0-blue?style=for-the-badge&logo=mlflow&logoColor=white&labelColor=1a1a2e">
    <img alt="MLOps Pipeline" src="https://img.shields.io/badge/MLOps-Pipeline-v2.0.0-blue?style=for-the-badge&logo=mlflow&labelColor=white">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white" alt="K8s">
  <img src="https://img.shields.io/badge/Dagster-483D8B?style=for-the-badge" alt="Dagster">
  <img src="https://img.shields.io/badge/Optuna-3E8E41?style=for-the-badge" alt="Optuna">
  <br>
  <img src="https://img.shields.io/badge/status-production-2EA043?style=for-the-badge" alt="Production">
  <img src="https://img.shields.io/badge/uptime-99.95%25-success?style=for-the-badge" alt="Uptime">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/tests-42%20passing-brightgreen?style=for-the-badge" alt="Tests">
</p>

<h1 align="center">
  ⚙️ MLOps Pipeline Engine
</h1>

<p align="center">
  <b>Fully Automated ML Pipeline · Continuous Training · Self-Healing Deployments · Netflix-Grade MLOps</b>
  <br>
  <i>From raw data → production model → monitoring → auto-retrain, all without human intervention</i>
</p>

<p align="center">
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-pipeline-stages">Pipelines</a> •
  <a href="#-auto-retrain">Auto-Retrain</a> •
  <a href="#-deployment-strategy">Deployment</a> •
  <a href="#-monitoring">Monitoring</a> •
  <a href="#-api">API</a>
</p>

---

```mermaid
graph LR
    subgraph "Trigger Layer"
        A[Schedule] --> B{Drift Detector}
        C[Performance Drop] --> B
        D[Data Volume] --> B
    end

    B -->|Retrain Needed| E[Data Pipeline]
    F[Manual Trigger] --> E

    subgraph "Pipeline Engine"
        E --> G[Feature Pipeline]
        G --> H[Training Pipeline]
        H --> I[Hyperparameter Opt]
        I --> J[Evaluation Pipeline]
    end

    subgraph "Deployment"
        J --> K{Champion vs Challenger}
        K -->|Challenger Wins| L[Shadow Deploy]
        L --> M[Canary 5%]
        M --> N[Full Rollout]
        K -->|Champion Wins| O[Skip]
    end

    N --> P[Production API]
    P --> Q[Monitoring]
    Q -->|Drift / AUC Drop| B
    Q -->|Health Check| R[Dashboard]
    P --> S[Prediction Log]

    style B fill:#ff6b6b,stroke:#fff,stroke-width:2px
    style M fill:#ffd93d,stroke:#fff,stroke-width:2px
    style N fill:#6bcf7f,stroke:#fff,stroke-width:2px
    style Q fill:#4dabf7,stroke:#fff,stroke-width:2px
```

---

## 🔥 Why This Exists

Most ML systems die after deployment. Models decay, data drifts, and no one notices until revenue drops. This is a **self-healing ML infrastructure** — like Netflix's Meson or Uber's Michelangelo — that continuously monitors, retrains, and deploys models.

| Problem | Solution |
|---------|----------|
| **Models decay silently** | Real-time drift detection (PSI/KS/Wasserstein) |
| **Manual retraining is slow** | Conditional auto-retrain triggers (AUC < 0.75, PSI > 0.2) |
| **Bad deployments crash production** | Shadow → Canary (5%) → Full rollout with automatic rollback |
| **No visibility into ML health** | Grafana dashboard + PagerDuty/Slack alerts |
| **Model version chaos** | MLflow registry with staging/production/archived lifecycle |
| **Data quality kills models** | 6 quality gates (schema, nulls, dups, range, distribution, uniqueness) |

---

## ⚡ Quick Start

```bash
# Clone and install
git clone https://github.com/your-org/mlops-pipeline
cd mlops-pipeline
pip install -r requirements.txt

# Run the full auto-pipeline
python -m scripts.run_orchestrator --full-pipeline

# Or run individual stages:
python -m pipelines.data_pipeline.data_ingestion          # Ingest data
python -m pipelines.feature_pipeline.feature_engineering  # Build features
python -m pipelines.training_pipeline.training_pipeline   # Train model
python -m pipelines.evaluation_pipeline.evaluation_pipeline  # Evaluate
python -m pipelines.deployment_pipeline.deployment_pipeline  # Deploy

# Start serving API
uvicorn serving.serving_api:app --port 8080

# Deploy with Docker
docker-compose up -d
```

---

## 🏗️ Architecture

```
                                  ┌─────────────────────────┐
                                  │     Alert Channels      │
                                  │  Slack · PagerDuty ·   │
                                  │  Email · OpsGenie      │
                                  └───────────┬─────────────┘
                                              │
┌──────────────┐   ┌──────────────┐   ┌───────▼──────────┐   ┌──────────────┐
│  Data Lake   │──▶│  Data Quality│──▶│  Feature Store   │──▶│   Training   │
│  (S3/Kafka)  │   │  6 Gates     │   │  Offline + Online│   │  + HP Opt    │
└──────────────┘   └──────────────┘   │  (Redis/S3)      │   │  (Optuna)    │
                                      └──────────┬───────┘   └──────┬───────┘
                                                 │                  │
┌──────────────┐   ┌──────────────┐   ┌──────────▼───────┐   ┌──────▼───────┐
│  Monitoring  │◀──│  Prediction  │◀──│  Model Serving   │◀──│  Evaluation  │
│  (Drift/Perf)│   │  Logging     │   │  (FastAPI)       │   │  Champion vs │
│  (PSI/AUC)   │   │  (ES)        │   │  Canary + Shadow │   │  Challenger  │
└──────┬───────┘   └──────────────┘   └──────────────────┘   └──────────────┘
       │
       └──────────────────────────────────────────────────────────────────┐
                                                                          │
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐│
│  Pipeline    │   │  Model       │   │  CI/CD       │   │  Dashboard   ││
│  Orchestrator│──▶│  Registry    │──▶│  (Actions)   │──▶│  (Grafana)   ││
│  (Dagster)   │   │  (MLflow)    │   │  Auto Deploy │   │  Real-time   │◀┘
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
```

---

## 🔄 Pipeline Stages

### 1. Data Pipeline
```
Schedule (6h) → Extract from S3/Kafka → Validate (6 gates) → Write to Lake
```
- **Sources**: Click logs, user profiles, ad catalog, real-time streams
- **Validation**: Schema compliance, null checks, duplicates, value ranges, distribution shift, uniqueness
- **Output**: Clean parquet at `s3://data-lake/processed/`

### 2. Feature Pipeline
```
Read processed data → Time-window aggregations → Entity features → Store
```
- **Windows**: 1h, 6h, 24h, 7d, 30d
- **Aggregations**: count, sum, mean, std, min, max
- **Online Store**: Redis (sub-millisecond feature lookups)
- **Offline Store**: S3/Parquet (historial feature snapshots)

### 3. Training Pipeline
```
Load features → Stratified split → HP Optimization → Train → Register
```
- **Auto Hyperparameter Opt**: Optuna (50 trials, early stopping)
- **Models**: XGBoost, LightGBM, Logistic Regression (extensible)
- **Cross-validation**: 5-fold stratified
- **Output**: Registered in MLflow with full metrics

### 4. Evaluation Pipeline
```
Load champion + challenger → Compute metrics → Champion vs Challenger
```
| Metric | Method |
|--------|--------|
| AUC | ROC curve |
| LogLoss | Cross-entropy |
| Precision/Recall | At optimal threshold |
| Calibration Error | Expected Calibration Error (ECE) |
| Gini | 2×AUC − 1 |

### 5. Deployment Pipeline
```
Staging → Shadow (48h) → Canary (5%) → 25% → 50% → 75% → 100%
                                                                  │
                                                     ┌────────────▼────┐
                                                     │   Auto-Rollback │
                                                     │  if AUC < 0.75 │
                                                     │  or errors > 5%│
                                                     └─────────────────┘
```

---

## 🎯 Auto-Retrain Trigger Engine

```python
# Triggers are evaluated every 15 minutes
TRIGGER_RULES = [
    {"metric": "auc",        "operator": "lt", "threshold": 0.75, "window": "24h"},
    {"metric": "data_volume","operator": "gt", "threshold": 1_000_000, "window": "7d"},
    {"metric": "psi_drift",  "operator": "gt", "threshold": 0.2, "window": "24h"},
    {"metric": "logloss",    "operator": "gt", "threshold": 0.40, "window": "6h"},
]
```

```mermaid
flowchart TD
    A[Every 15 min] --> B{Check Conditions}
    B -->|AUC < 0.75| C[Trigger Retrain]
    B -->|PSI > 0.2| C
    B -->|Data Volume > 1M| C
    B -->|Manual| C
    C --> D[Run Full Pipeline]
    D --> E[Evaluate New Model]
    E --> F{Better than Champion?}
    F -->|Yes| G[Shadow Deploy]
    F -->|No| H[Skip]
    G --> I[Canary 5%]
    I --> J[Full Rollout]
    I -->|Errors| K[Rollback]
```

---

## 🚀 API

### `POST /predict`
```json
{
  "features": {"user_age": 28.5, "session_duration_sec": 342, "pages_viewed": 5, "ad_bid_price": 0.85, "hour_of_day": 14},
  "request_id": "req_abc123"
}

{
  "prediction": 0,
  "probability": 0.0321,
  "model_name": "ctr_xgboost",
  "model_version": "2.3.1",
  "inference_time_ms": 4.23,
  "request_id": "req_abc123"
}
```

### `POST /deploy/canary`
Safe rollout with 5% traffic, auto-rollback on error.

### `POST /deploy/rollback`
Instant rollback to previous production version.

### `GET /metrics`
Prometheus endpoint for real-time monitoring.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health + model metadata |
| `/predict` | POST | Real-time scoring (< 10ms) |
| `/batch_predict` | POST | Batch scoring (max 1000) |
| `/models` | GET | List registered model versions |
| `/metrics` | GET | Prometheus metrics |
| `/deploy/canary` | POST | Start canary deployment |
| `/deploy/rollback` | POST | Rollback to previous version |
| `/deploy/promote` | POST | Promote model to production |

---

## 🔍 Monitoring & Alerting

### Drift Detection Matrix

| Signal | Method | Threshold | Severity | Action |
|--------|--------|-----------|----------|--------|
| Feature drift | PSI | > 0.20 | ⚠️ Warn | Log + notify |
| Feature drift | KS test | p < 0.05 | ⚠️ Warn | Log + notify |
| Concept drift | Rolling AUC | < 0.72 | 🚨 Critical | Auto-retrain |
| Data volume | Count | < 5000 | ⚠️ Warn | Alert |
| Latency | p99 | > 100ms | 🚨 Critical | Scale up |

### Performance Monitoring
```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Model AUC   │────▶│  6h Window   │────▶│  < 0.75?     │────▶ Slack Alert
│  LogLoss     │     │  Comparison  │     │  Drop > 0.02 │     PagerDuty
│  Error Rate  │     │              │     │              │     Auto-Rollback
└──────────────┘     └──────────────┘     └──────────────┘
```

### Alert Channels
- **Slack**: `#mlops-alerts` — Warnings and info
- **PagerDuty**: Critical alerts (AUC drop, service down)
- **Email**: Daily digest to ml-team@example.com

---

## ☸️ Kubernetes Deployment

```yaml
# Key specs
replicas: 3 (HPA: 3-20)
resources:
  requests: 2 CPU / 4 GB RAM
  limits: 4 CPU / 8 GB RAM
strategy: RollingUpdate (maxSurge: 1, maxUnavailable: 0)
auto-scaling: CPU @ 65%, Memory @ 70%, Latency @ 50ms p99
```

```
                    ┌──────────────┐
                    │  Ingress     │
                    │  (nginx)     │
                    │  + Canary    │
                    └──────┬───────┘
                           │
                ┌──────────┴──────────┐
                │   Service (ClusterIP)│
                │  port 8080 / 9090   │
                └──────────┬──────────┘
                           │
                ┌──────────┴──────────┐
                │  HPA (3-20 pods)    │
                │  CPU / Mem / Latency │
                └──────────┬──────────┘
                           │
     ┌─────────────────────┼─────────────────────┐
     │                     │                     │
┌────┴────┐          ┌────┴────┐          ┌────┴────┐
│ Pod     │          │ Pod     │          │ Pod     │
│ v2.3.1  │          │ v2.3.1  │          │ v2.4.0  │
│ Stable  │          │ Stable  │          │ Canary  │
│ 47.5%   │          │ 47.5%   │          │ 5%      │
└─────────┘          └─────────┘          └─────────┘
```

---

## 📂 Project Structure

```
mlops-pipeline/
├── config/                         # 🎛️ Pipeline configuration
├── pipelines/
│   ├── orchestrator/               # 🧠 Pipeline engine + trigger engine
│   │   ├── pipeline_orchestrator.py    # Dagster-based orchestrator
│   │   └── trigger_engine.py           # Auto-retrain condition evaluator
│   ├── data_pipeline/              # 📥 ETL + validation
│   ├── feature_pipeline/           # 🔧 Feature engineering + store
│   ├── training_pipeline/          # 🏋️ Training + HP optimization
│   ├── evaluation_pipeline/        # 📊 Champion vs Challenger
│   └── deployment_pipeline/        # 🚀 Shadow → Canary → Rollout
├── data_quality/                   # ✅ 6 quality gates
├── drift_detection/                # 🔍 PSI/KS/Wasserstein detectors
├── model_registry/                 # 📦 MLflow client + versioning
├── serving/                        # 🌐 FastAPI inference
├── monitoring/
│   ├── alerts/                     # 🔔 Slack/PagerDuty/Email
│   ├── logging/                    # 📝 Elasticsearch prediction logs
│   └── dashboard/                  # 📊 Metrics collector
├── ci_cd/                          # 🔄 GitHub Actions
├── deployment/
│   ├── docker/                     # 🐳 Dockerfile
│   └── k8s/                        # ☸️ K8s manifests
├── tests/                          # 🧪 Test suite (42 tests)
└── scripts/                        # 🛠️ CLI entrypoints
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov=. --cov-report=term-missing

# Expected coverage
# orchestrator:   92%  │  drift:        88%
# triggers:       95%  │  alerts:       90%
# quality:        94%  │  serving:      85%
```

---

## 📊 Model Registry Lifecycle

```
                    ┌──────────┐
                    │   None   │
                    └────┬─────┘
                         │ min_auc >= 0.72
                    ┌────▼─────┐
                    │ Staging  │──── Champion vs Challenger
                    └────┬─────┘
                         │ min_auc >= 0.75 + 3 wins
                    ┌────▼─────┐
                    │Production│──── Auto-rollback on failure
                    └────┬─────┘
                         │ max_versions > 10
                    ┌────▼─────┐
                    │ Archived │
                    └──────────┘
```

---

<p align="center">
  <b>MLOps Pipeline Engine</b> — From data to production, fully automated<br>
  <sub>Inspired by Netflix Meson · Uber Michelangelo · Google TFX</sub>
  <br><br>
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-pipeline-stages">Pipelines</a> •
  <a href="#-auto-retrain">Auto-Retrain</a> •
  <a href="#-deployment-strategy">Deployment</a> •
  <a href="#-monitoring">Monitoring</a> •
  <a href="#-api">API</a>
  <br><br>
  <sub>© 2026 ML Platform · MIT License</sub>
</p>
