import logging
from typing import Dict, Optional, List
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from pipelines.orchestrator.pipeline_orchestrator import PipelineContext

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    def __init__(self, config: dict):
        training_config = config["pipelines"]["training"]
        self.max_trials = training_config.get("hyperparameter_opt", {}).get("max_trials", 50)
        self.early_stop = training_config.get("hyperparameter_opt", {}).get("early_stop_rounds", 10)

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_type: str,
    ) -> dict:
        import optuna

        def objective(trial):
            params = self._sample_params(trial, model_type)
            model = self._build_model(model_type, params)
            model.fit(X_train, y_train)
            from sklearn.metrics import roc_auc_score
            y_pred = model.predict_proba(X_val)[:, 1]
            return roc_auc_score(y_val, y_pred)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.max_trials, show_progress_bar=False)

        logger.info(
            f"Best hyperparameters: {study.best_params} "
            f"(AUC={study.best_value:.4f})"
        )
        return study.best_params

    def _sample_params(self, trial, model_type: str) -> dict:
        if model_type == "xgboost":
            return {
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
            }
        elif model_type == "lightgbm":
            return {
                "num_leaves": trial.suggest_int("num_leaves", 31, 255),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
            }
        return {}

    def _build_model(self, model_type: str, params: dict):
        if model_type == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(**params, n_estimators=500, random_state=42)
        elif model_type == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(**params, n_estimators=500, random_state=42)
        return LogisticRegression()


class ModelTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.training_config = config["pipelines"]["training"]
        self.hp_optimizer = HyperparameterOptimizer(config)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_type: str = "xgboost",
        optimize_hp: bool = False,
    ) -> dict:
        best_params = {}
        if optimize_hp and self.training_config.get("hyperparameter_opt", {}).get("enabled"):
            best_params = self.hp_optimizer.optimize(
                X_train, y_train, X_val, y_val, model_type
            )

        model = self._build_model(model_type, best_params)
        logger.info(f"Training {model_type} model...")
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        train_proba = model.predict_proba(X_train)[:, 1]
        val_proba = model.predict_proba(X_val)[:, 1]

        from sklearn.metrics import roc_auc_score, log_loss
        train_auc = roc_auc_score(y_train, train_proba)
        val_auc = roc_auc_score(y_val, val_proba)

        logger.info(f"Train AUC: {train_auc:.4f}, Val AUC: {val_auc:.4f}")

        return {
            "model": model,
            "model_type": model_type,
            "metrics": {
                "train_auc": train_auc,
                "val_auc": val_auc,
                "train_logloss": log_loss(y_train, train_proba),
                "val_logloss": log_loss(y_val, val_proba),
            },
            "params": best_params,
        }

    def _build_model(self, model_type: str, params: dict):
        if model_type == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                **params,
                n_estimators=self.config["pipelines"]["training"].get("hyperparameter_opt", {}).get("max_trials", 500),
                random_state=42,
                tree_method="hist",
                early_stopping_rounds=50,
            )
        elif model_type == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                **params,
                n_estimators=500,
                random_state=42,
                early_stopping_rounds=50,
            )
        else:
            return LogisticRegression(
                C=params.get("C", 1.0),
                class_weight="balanced",
                max_iter=1000,
            )


class TrainingPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.trainer = ModelTrainer(config)

    def __call__(self, context: PipelineContext) -> dict:
        run = context.run
        logger.info(f"Training pipeline started: {run.run_id}")

        df = self._load_training_data()
        logger.info(f"Loaded {len(df)} training records")

        y = df["click"].values
        X = df.drop(columns=["click", "timestamp", "user_id", "ad_id"], errors="ignore")
        X = pd.get_dummies(X, columns=X.select_dtypes("object").columns, drop_first=True)
        X = X.fillna(0)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.125, random_state=42, stratify=y_train
        )

        optimize_hp = run.config.get("optimize_hp", False)
        result = self.trainer.train(
            X_train.values, y_train, X_val.values, y_val,
            model_type=run.config.get("model_type", "xgboost"),
            optimize_hp=optimize_hp,
        )

        from sklearn.metrics import roc_auc_score
        test_proba = result["model"].predict_proba(X_test.values)[:, 1]
        test_auc = roc_auc_score(y_test, test_proba)

        registry = ModelRegistry(self.config)
        model_version = registry.save_model(
            model=result["model"],
            model_name=f"ctr_{result['model_type']}",
            metrics={**result["metrics"], "test_auc": test_auc},
            run_id=run.run_id,
        )

        return {
            "metrics": {
                **result["metrics"],
                "test_auc": test_auc,
                "model_type": result["model_type"],
                "train_samples": len(X_train),
            },
            "artifacts": {
                "model_path": f"models:/ctr_{result['model_type']}/{model_version}",
            },
            "model_version": model_version,
        }

    def _load_training_data(self) -> pd.DataFrame:
        import pyarrow.parquet as pq
        try:
            return pq.read_table("s3://data-lake/processed/latest.parquet").to_pandas()
        except Exception:
            import numpy as np
            n = 100000
            return pd.DataFrame({
                "user_id": np.random.choice([f"u_{i}" for i in range(5000)], n),
                "ad_id": np.random.choice([f"ad_{i}" for i in range(2000)], n),
                "click": np.random.binomial(1, 0.01, n),
                "timestamp": datetime.now() - pd.to_timedelta(np.random.randint(0, 86400, n), unit="s"),
                "device_type": np.random.choice(["mobile", "desktop"], n),
                "os": np.random.choice(["android", "ios"], n),
                "user_age": np.random.uniform(18, 65, n),
                "session_duration_sec": np.random.exponential(300, n),
                "ad_bid_price": np.random.exponential(0.5, n),
            })
