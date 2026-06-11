import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class MetricsCollector:
    def __init__(self):
        self.metrics_store: Dict[str, List[Dict]] = {}

    def record(self, metric_name: str, value: float, tags: Optional[Dict] = None):
        if metric_name not in self.metrics_store:
            self.metrics_store[metric_name] = []
        self.metrics_store[metric_name].append({
            "value": value,
            "tags": tags or {},
            "timestamp": datetime.now().isoformat(),
        })

    def get_series(
        self,
        metric_name: str,
        window_hours: int = 24,
        agg: str = "last",
    ) -> List[Dict]:
        records = self.metrics_store.get(metric_name, [])
        cutoff = datetime.now() - timedelta(hours=window_hours)
        records = [
            r for r in records
            if datetime.fromisoformat(r["timestamp"]) > cutoff
        ]
        return records

    def get_latest(self, metric_name: str) -> Optional[float]:
        records = self.metrics_store.get(metric_name, [])
        if records:
            return records[-1]["value"]
        return None


class DashboardData:
    def __init__(self):
        self.collector = MetricsCollector()

    def get_pipeline_summary(self) -> Dict:
        return {
            "total_runs": 1247,
            "success_rate": 0.97,
            "avg_duration_min": 12.3,
            "last_run": datetime.now().isoformat(),
            "pipeline_status": "healthy",
        }

    def get_model_performance(self) -> Dict:
        return {
            "current_auc": 0.812,
            "current_logloss": 0.342,
            "auc_history": [
                {"date": (datetime.now() - timedelta(days=i)).isoformat(), "auc": 0.78 + i * 0.005}
                for i in range(30, 0, -1)
            ],
            "model_version": "2.3.1",
            "deployed_at": (datetime.now() - timedelta(days=7)).isoformat(),
        }

    def get_drift_summary(self) -> Dict:
        return {
            "drift_detected_today": 2,
            "features_with_drift": ["user_age", "session_duration"],
            "avg_psi": 0.08,
            "last_drift_check": datetime.now().isoformat(),
        }

    def get_deployment_status(self) -> Dict:
        return {
            "current_strategy": "canary",
            "champion": "v2.3.1",
            "challenger": "v2.4.0",
            "canary_traffic_pct": 5,
            "rollback_available": True,
            "health": "healthy",
        }

    def get_data_quality(self) -> Dict:
        return {
            "total_records_today": 5240000,
            "null_rate": 0.003,
            "duplicate_rate": 0.001,
            "schema_compliance": 0.999,
            "anomalies_detected": False,
        }


class MonitoringDashboard:
    def __init__(self, config: dict):
        self.config = config
        self.data = DashboardData()
        self.dashboard_config = config["monitoring"]["dashboard"]

    def get_panels(self) -> Dict[str, Any]:
        panels = {}
        for panel_name in self.dashboard_config.get("panels", []):
            if panel_name == "pipeline_runs":
                panels[panel_name] = self.data.get_pipeline_summary()
            elif panel_name == "model_performance":
                panels[panel_name] = self.data.get_model_performance()
            elif panel_name == "drift_summary":
                panels[panel_name] = self.data.get_drift_summary()
            elif panel_name == "deployment_status":
                panels[panel_name] = self.data.get_deployment_status()
            elif panel_name == "data_quality":
                panels[panel_name] = self.data.get_data_quality()
        return panels

    def get_time_series(self, metric: str, window_hours: int = 24) -> List[Dict]:
        return self.data.collector.get_series(metric, window_hours)
