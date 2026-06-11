import logging
import json
from typing import Dict, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class PredictionLogEntry:
    def __init__(
        self,
        features: Dict,
        prediction: int,
        probability: float,
        model_name: str,
        model_version: str,
        request_id: str,
        ground_truth: Optional[int] = None,
        latency_ms: Optional[float] = None,
    ):
        self.request_id = request_id
        self.features = features
        self.prediction = prediction
        self.probability = probability
        self.model_name = model_name
        self.model_version = model_version
        self.ground_truth = ground_truth
        self.latency_ms = latency_ms
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "prediction": self.prediction,
            "probability": self.probability,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "ground_truth": self.ground_truth,
            "latency_ms": self.latency_ms,
        }


class ElasticsearchLogger:
    def __init__(self, hosts: list = None, index_prefix: str = "mlops-"):
        self.hosts = hosts or ["http://elasticsearch:9200"]
        self.index_prefix = index_prefix
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from elasticsearch import Elasticsearch
            self._client = Elasticsearch(self.hosts)
        return self._client

    def log_prediction(self, entry: PredictionLogEntry):
        index = f"{self.index_prefix}predictions-{datetime.now().strftime('%Y.%m.%d')}"
        self.client.index(index=index, body=entry.to_dict())

    def log_metrics(self, metrics: Dict, model_name: str, model_version: str):
        index = f"{self.index_prefix}metrics-{datetime.now().strftime('%Y.%m.%d')}"
        doc = {
            "timestamp": datetime.now().isoformat(),
            "model_name": model_name,
            "model_version": model_version,
            **metrics,
        }
        self.client.index(index=index, body=doc)

    def log_drift(self, drift_data: Dict):
        index = f"{self.index_prefix}drift-{datetime.now().strftime('%Y.%m.%d')}"
        self.client.index(index=index, body=drift_data)


class PredictionLogger:
    def __init__(self, config: dict):
        self.config = config
        self.logging_config = config["monitoring"]["logging"]
        self.sampling_rate = self.logging_config.get("prediction_sampling_rate", 1.0)
        self.backend = self.logging_config.get("backend", "elasticsearch")

        if self.backend == "elasticsearch":
            self.logger = ElasticsearchLogger(
                index_prefix=self.logging_config.get("index_prefix", "mlops-"),
            )
        else:
            self.logger = None

    def log(self, entry: PredictionLogEntry):
        import random
        if random.random() > self.sampling_rate:
            return

        if self.logger:
            try:
                self.logger.log_prediction(entry)
            except Exception as e:
                logger.error(f"Failed to log prediction: {e}")

    def log_model_metrics(self, metrics: Dict, model_name: str, model_version: str):
        if self.logger:
            try:
                self.logger.log_metrics(metrics, model_name, model_version)
            except Exception as e:
                logger.error(f"Failed to log metrics: {e}")

    def log_drift(self, drift_data: Dict):
        if self.logger:
            try:
                self.logger.log_drift(drift_data)
            except Exception as e:
                logger.error(f"Failed to log drift: {e}")
