import logging
import tempfile
import os
from typing import Optional, Dict, List, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, config: dict):
        self.config = config
        self.registry_config = config["model_registry"]
        self.tracking_uri = self.registry_config["tracking_uri"]
        self.client = self._init_client()

    def _init_client(self):
        import mlflow
        mlflow.set_tracking_uri(self.tracking_uri)
        from mlflow.tracking import MlflowClient
        return MlflowClient(self.tracking_uri)

    def save_model(
        self,
        model: Any,
        model_name: str,
        metrics: dict,
        run_id: Optional[str] = None,
        params: Optional[dict] = None,
    ) -> str:
        import mlflow

        with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            if params:
                mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = os.path.join(tmpdir, "model")
                import cloudpickle as pickle
                with open(model_path, "wb") as f:
                    pickle.dump(model, f)
                mlflow.log_artifact(model_path, "model")

            run_id = mlflow.active_run().info.run_id
            model_uri = f"runs:/{run_id}/model"
            result = mlflow.register_model(model_uri, model_name)
            version = result.version

            for key, value in metrics.items():
                self.client.set_model_version_tag(
                    model_name, version, key, str(value)
                )

            self._apply_staging_rules(model_name, version, metrics)
            logger.info(f"Registered {model_name} v{version} (AUC={metrics.get('val_auc', 'N/A')})")
            return version

    def _apply_staging_rules(self, model_name: str, version: str, metrics: dict):
        rules = self.registry_config["staging_rules"]
        auc = metrics.get("val_auc", 0)

        if auc >= rules.get("min_auc", 0.72):
            self.client.transition_model_version_stage(
                model_name, version, "Staging"
            )
            logger.info(f"{model_name} v{version} promoted to Staging")

    def promote_to_production(self, model_name: str, version: str) -> bool:
        rules = self.registry_config["production_rules"]
        tags = self.client.get_model_version(model_name, version).tags
        auc = float(tags.get("val_auc", 0))

        if auc >= rules.get("min_auc", 0.75):
            self.client.transition_model_version_stage(
                model_name, version, "Production"
            )
            logger.info(f"{model_name} v{version} promoted to Production")
            return True

        logger.warning(
            f"{model_name} v{version} AUC={auc:.4f} < {rules['min_auc']}, "
            f"cannot promote"
        )
        return False

    def get_production_model(self, model_name: str) -> Optional[Dict]:
        versions = self.client.get_latest_versions(model_name, stages=["Production"])
        if not versions:
            versions = self.client.get_latest_versions(model_name, stages=["Staging"])
        if not versions:
            return None
        v = versions[0]
        return {
            "name": model_name,
            "version": v.version,
            "stage": v.current_stage,
            "run_id": v.run_id,
            "tags": v.tags,
        }

    def get_model_versions(self, model_name: str) -> List[Dict]:
        versions = self.client.search_model_versions(f"name='{model_name}'")
        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "tags": v.tags,
                "created_at": v.creation_timestamp,
            }
            for v in sorted(versions, key=lambda x: x.version, reverse=True)
        ]

    def download_model(self, model_name: str, version: str) -> Any:
        import mlflow
        path = mlflow.artifacts.download_artifacts(
            f"models:/{model_name}/{version}"
        )
        import cloudpickle as pickle
        model_path = os.path.join(path, "model", "model")
        with open(model_path, "rb") as f:
            return pickle.load(f)

    def rollback(self, model_name: str) -> Optional[str]:
        prod_versions = self.client.get_latest_versions(
            model_name, stages=["Production"]
        )
        if not prod_versions:
            logger.warning(f"No production version found for {model_name}")
            return None

        current_version = prod_versions[0].version
        self.client.transition_model_version_stage(
            model_name, current_version, "Archived"
        )

        staging_versions = self.client.get_latest_versions(
            model_name, stages=["Staging"]
        )
        target = staging_versions[0] if staging_versions else None

        if not target:
            all_versions = self.client.search_model_versions(
                f"name='{model_name}'"
            )
            non_prod = [v for v in all_versions if v.current_stage not in ("Production", "Archived")]
            target = non_prod[0] if non_prod else None

        if target:
            self.client.transition_model_version_stage(
                model_name, target.version, "Production"
            )
            logger.info(
                f"Rolled back {model_name} from v{current_version} to v{target.version}"
            )
            return target.version

        logger.warning(f"No rollback target found for {model_name}")
        return None

    def champion_challenger_compare(
        self, model_name: str, challenger_version: str, champion_metrics: dict
    ) -> bool:
        tags = self.client.get_model_version(model_name, challenger_version).tags
        challenger_auc = float(tags.get("val_auc", 0))
        champion_auc = champion_metrics.get("auc", 0)
        min_improvement = self.registry_config["production_rules"].get(
            "min_improvement", 0.01
        )

        if challenger_auc > champion_auc + min_improvement:
            logger.info(
                f"Challenger v{challenger_version} (AUC={challenger_auc:.4f}) "
                f"beats champion (AUC={champion_auc:.4f})"
            )
            return True
        return False
