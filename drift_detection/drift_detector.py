import logging
from typing import Dict, List, Optional, Tuple
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

logger = logging.getLogger(__name__)


class DataDriftDetector:
    def __init__(self, config: dict):
        drift_config = config["monitoring"]["drift"]
        self.methods = drift_config.get("methods", ["psi"])
        self.psi_threshold = drift_config.get("psi_threshold", 0.2)
        self.ks_p_threshold = drift_config.get("ks_p_value_threshold", 0.05)
        self.window_size = drift_config.get("window_size", 100000)
        self.check_frequency = drift_config.get("check_frequency_minutes", 15)

        self.reference_distributions: Dict[str, np.ndarray] = {}
        self.recent_data: deque = deque(maxlen=self.window_size)
        self.drift_history: List[Dict] = []

    def set_reference(self, feature_name: str, distribution: np.ndarray):
        self.reference_distributions[feature_name] = distribution
        logger.info(f"Reference distribution set for '{feature_name}' ({len(distribution)} samples)")

    def compute_psi(self, expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        bin_edges = np.histogram_bin_edges(expected, bins=bins)
        expected_hist, _ = np.histogram(expected, bins=bin_edges, density=True)
        actual_hist, _ = np.histogram(actual, bins=bin_edges, density=True)

        expected_pct = expected_hist / (expected_hist.sum() + 1e-10)
        actual_pct = actual_hist / (actual_hist.sum() + 1e-10)

        expected_pct = np.clip(expected_pct, 1e-10, None)
        actual_pct = np.clip(actual_pct, 1e-10, None)

        psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
        return float(max(0, psi))

    def detect_feature_drift(self, feature_name: str, current_values: np.ndarray) -> Dict:
        if feature_name not in self.reference_distributions:
            return {"drift_detected": False, "reason": "no_reference"}

        ref = self.reference_distributions[feature_name]
        results = {"feature": feature_name, "timestamp": datetime.now().isoformat()}

        for method in self.methods:
            if method == "psi":
                score = self.compute_psi(ref, current_values)
                results["psi"] = score
                results["psi_drift"] = score > self.psi_threshold

            elif method == "ks_test":
                stat, p_value = ks_2samp(ref, current_values)
                results["ks_statistic"] = float(stat)
                results["ks_p_value"] = float(p_value)
                results["ks_drift"] = p_value < self.ks_p_threshold

            elif method == "wasserstein":
                distance = float(wasserstein_distance(ref, current_values))
                results["wasserstein_distance"] = distance

        any_drift = results.get("psi_drift", False) or results.get("ks_drift", False)
        results["drift_detected"] = any_drift

        if any_drift:
            logger.warning(
                f"Drift detected in '{feature_name}': "
                f"PSI={results.get('psi', 0):.4f}, "
                f"KS p={results.get('ks_p_value', 1):.4f}"
            )

        return results

    def detect_batch_drift(
        self, features: pd.DataFrame, predictions: np.ndarray
    ) -> Dict[str, Dict]:
        results = {}
        for col in features.columns:
            if col in self.reference_distributions:
                results[col] = self.detect_feature_drift(
                    col, features[col].values
                )

        if predictions is not None and "prediction" in self.reference_distributions:
            results["prediction"] = self.detect_feature_drift(
                "prediction", predictions
            )

        self.drift_history.append({
            "timestamp": datetime.now().isoformat(),
            "results": results,
        })
        return results

    def get_drift_summary(self) -> Dict:
        if not self.drift_history:
            return {"total_checks": 0, "drift_events": 0}
        latest = self.drift_history[-1]["results"]
        drift_count = sum(
            1 for r in latest.values() if r.get("drift_detected")
        )
        return {
            "total_checks": len(latest),
            "drift_events": drift_count,
            "drift_rate": drift_count / max(len(latest), 1),
            "last_check": self.drift_history[-1]["timestamp"],
        }


class ConceptDriftDetector:
    def __init__(self, config: dict):
        self.config = config
        self.performance_window: deque = deque(maxlen=1000)
        self.alert_threshold = config["monitoring"]["performance"]["thresholds"].get(
            "auc_min", 0.72
        )

    def add_prediction(self, y_true: float, y_proba: float, timestamp: Optional[datetime] = None):
        self.performance_window.append({
            "y_true": y_true,
            "y_proba": y_proba,
            "timestamp": timestamp or datetime.now(),
        })

    def detect_concept_drift(self, window_size: int = 1000) -> Dict:
        if len(self.performance_window) < 100:
            return {"drift_detected": False, "reason": "insufficient_data"}

        from sklearn.metrics import roc_auc_score
        recent = list(self.performance_window)[-window_size:]
        y_true = np.array([r["y_true"] for r in recent])
        y_proba = np.array([r["y_proba"] for r in recent])

        if len(np.unique(y_true)) < 2:
            return {"drift_detected": False, "reason": "single_class"}

        current_auc = roc_auc_score(y_true, y_proba)
        drift_detected = current_auc < self.alert_threshold

        return {
            "drift_detected": drift_detected,
            "current_auc": current_auc,
            "threshold": self.alert_threshold,
            "window_size": len(recent),
            "sample_size": len(y_true),
            "timestamp": datetime.now().isoformat(),
        }


class DriftOrchestrator:
    def __init__(self, config: dict):
        self.config = config
        self.data_drift = DataDriftDetector(config)
        self.concept_drift = ConceptDriftDetector(config)
        self.drift_alerts_enabled = True

    def check_all(self, features: pd.DataFrame, predictions: np.ndarray, y_true: np.ndarray) -> Dict:
        data_drift_results = self.data_drift.detect_batch_drift(features, predictions)
        concept_drift_result = self.concept_drift.detect_concept_drift()

        combined = {
            "data_drift": data_drift_results,
            "concept_drift": concept_drift_result,
            "any_drift": (
                any(r.get("drift_detected") for r in data_drift_results.values())
                or concept_drift_result.get("drift_detected", False)
            ),
            "timestamp": datetime.now().isoformat(),
        }

        if combined["any_drift"] and self.drift_alerts_enabled:
            self._send_drift_alert(combined)

        return combined

    def _send_drift_alert(self, drift_data: Dict):
        from monitoring.alerts.alert_manager import AlertManager
        alert_mgr = AlertManager(self.config)
        alert_mgr.send_alert(
            level="warn",
            title="ML Drift Detected",
            message=f"Data/concept drift detected at {drift_data['timestamp']}",
            metadata=drift_data,
        )
