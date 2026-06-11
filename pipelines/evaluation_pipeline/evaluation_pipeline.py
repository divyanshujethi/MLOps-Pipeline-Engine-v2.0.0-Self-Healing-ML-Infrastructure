import logging
from typing import Dict, List, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

from pipelines.orchestrator.pipeline_orchestrator import PipelineContext

logger = logging.getLogger(__name__)


class ModelEvaluator:
    def __init__(self, config: dict):
        self.config = config
        self.eval_config = config["pipelines"]["evaluation"]

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
    ) -> Dict[str, float]:
        metrics = {}
        for metric_name in self.eval_config.get("metrics", []):
            try:
                value = self._compute_metric(metric_name, y_true, y_pred, y_proba)
                metrics[metric_name] = value
            except Exception as e:
                logger.warning(f"Failed to compute {metric_name}: {e}")
        return metrics

    def _compute_metric(
        self, name: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> float:
        if name == "auc":
            if len(np.unique(y_true)) > 1:
                return float(roc_auc_score(y_true, y_proba))
            return 0.5
        elif name == "logloss":
            return float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7)))
        elif name == "precision":
            return float(precision_score(y_true, y_pred, zero_division=0))
        elif name == "recall":
            return float(recall_score(y_true, y_pred, zero_division=0))
        elif name == "f1":
            return float(f1_score(y_true, y_pred, zero_division=0))
        elif name == "average_precision":
            return float(average_precision_score(y_true, y_proba))
        elif name == "calibration_error":
            return float(self._expected_calibration_error(y_true, y_proba))
        return 0.0

    def _expected_calibration_error(
        self, y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
    ) -> float:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.clip(np.digitize(y_proba, bin_boundaries) - 1, 0, n_bins - 1)
        ece = 0.0
        for i in range(n_bins):
            mask = bin_indices == i
            if np.any(mask):
                bin_acc = np.mean(y_true[mask])
                bin_conf = np.mean(y_proba[mask])
                ece += np.abs(bin_acc - bin_conf) * np.sum(mask) / len(y_true)
        return float(ece)

    def champion_challenger_analysis(
        self,
        champion_proba: np.ndarray,
        challenger_proba: np.ndarray,
        y_true: np.ndarray,
    ) -> Dict:
        champ_auc = roc_auc_score(y_true, champion_proba)
        chall_auc = roc_auc_score(y_true, challenger_proba)
        improvement = chall_auc - champ_auc

        min_improvement = self.eval_config.get("champion_challenger", {}).get(
            "min_improvement", 0.01
        )
        challenger_wins = improvement > min_improvement

        return {
            "champion_auc": champ_auc,
            "challenger_auc": chall_auc,
            "improvement": improvement,
            "challenger_wins": challenger_wins,
            "min_improvement_required": min_improvement,
        }


class EvaluationPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.evaluator = ModelEvaluator(config)
        self.registry = None

    def __call__(self, context: PipelineContext) -> dict:
        run = context.run
        logger.info(f"Evaluation pipeline started: {run.run_id}")

        from model_registry.model_registry_client import ModelRegistry
        self.registry = ModelRegistry(self.config)

        champion = self.registry.get_production_model("ctr_xgboost")
        challenger_version = run.config.get("challenger_version")

        champion_proba, challenger_proba, y_true = self._load_evaluation_data(
            champion, challenger_version
        )

        y_pred_champ = (champion_proba >= 0.5).astype(int) if champion_proba is not None else None
        y_pred_chall = (challenger_proba >= 0.5).astype(int) if challenger_proba is not None else None

        champion_metrics = {}
        if y_pred_champ is not None:
            champion_metrics = self.evaluator.evaluate(y_true, y_pred_champ, champion_proba)
            logger.info(f"Champion metrics: {champion_metrics}")

        challenger_metrics = {}
        if y_pred_chall is not None:
            challenger_metrics = self.evaluator.evaluate(y_true, y_pred_chall, challenger_proba)
            logger.info(f"Challenger metrics: {challenger_metrics}")

        cc_result = {}
        if champion_proba is not None and challenger_proba is not None:
            cc_result = self.evaluator.champion_challenger_analysis(
                champion_proba, challenger_proba, y_true
            )
            logger.info(
                f"Champion-Challenger: champ AUC={cc_result['champion_auc']:.4f}, "
                f"chall AUC={cc_result['challenger_auc']:.4f}, "
                f"improvement={cc_result['improvement']:.4f}"
            )

        if cc_result.get("challenger_wins") and challenger_version:
            promoted = self.registry.promote_to_production(
                "ctr_xgboost", challenger_version
            )
            logger.info(f"Challenger promoted to production: {promoted}")

        return {
            "metrics": {
                "champion": champion_metrics,
                "challenger": challenger_metrics,
                "champion_challenger": cc_result,
            },
            "artifacts": {
                "champion_version": champion["version"] if champion else None,
                "challenger_version": challenger_version,
            },
        }

    def _load_evaluation_data(
        self,
        champion: Optional[Dict],
        challenger_version: Optional[str],
    ):
        import numpy as np
        n = 50000
        y_true = np.random.binomial(1, 0.01, n)
        champion_proba = None
        challenger_proba = None

        if champion:
            model = self.registry.download_model(
                champion["name"], champion["version"]
            )
            X_dummy = np.random.randn(n, 10)
            champion_proba = model.predict_proba(X_dummy)[:, 1]

        if challenger_version:
            model = self.registry.download_model("ctr_xgboost", challenger_version)
            X_dummy = np.random.randn(n, 10)
            challenger_proba = model.predict_proba(X_dummy)[:, 1]

        return champion_proba, challenger_proba, y_true
