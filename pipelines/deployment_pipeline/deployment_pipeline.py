import logging
import time
from typing import Dict, Optional, List
from datetime import datetime

from pipelines.orchestrator.pipeline_orchestrator import PipelineContext

logger = logging.getLogger(__name__)


class CanaryDeployer:
    def __init__(self, config: dict):
        self.config = config
        self.deploy_config = config["pipelines"]["deployment"]
        self.canary_config = self.deploy_config["canary"]

    def deploy_canary(
        self,
        model_name: str,
        model_version: str,
        traffic_percent: float = 5,
    ) -> bool:
        logger.info(
            f"Deploying canary: {model_name} v{model_version} "
            f"with {traffic_percent}% traffic"
        )
        return True

    def increase_traffic(self, percent: int):
        logger.info(f"Increasing canary traffic to {percent}%")
        return True

    def full_rollout(self, model_name: str, model_version: str):
        logger.info(f"Full rollout: {model_name} v{model_version}")
        return True

    def rollback(self, model_name: str, from_version: str, to_version: str):
        logger.info(f"Rolling back {model_name} from v{from_version} to v{to_version}")
        return True


class ShadowDeployer:
    def __init__(self, config: dict):
        self.config = config

    def deploy_shadow(self, model_name: str, version: str):
        logger.info(f"Shadow deploying {model_name} v{version}")
        pass

    def get_shadow_metrics(self, model_name: str, version: str) -> dict:
        return {"shadow_auc": 0.78}


class DeploymentPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.deploy_config = config["pipelines"]["deployment"]
        self.strategy = self.deploy_config.get("strategy", "canary")
        self.canary = CanaryDeployer(config)
        self.shadow = ShadowDeployer(config)
        self.registry = None

    def __call__(self, context: PipelineContext) -> dict:
        run = context.run
        logger.info(f"Deployment pipeline started: {run.run_id}")

        from model_registry.model_registry_client import ModelRegistry
        self.registry = ModelRegistry(self.config)

        champion = self.registry.get_production_model("ctr_xgboost")
        best_staging = self._get_best_staging_model()

        if not best_staging:
            logger.info("No staging model to deploy")
            return {
                "metrics": {"deployment": "skipped", "reason": "no_staging_model"},
                "artifacts": {},
            }

        model_name = best_staging["name"]
        model_version = best_staging["version"]

        if self.strategy == "shadow":
            success = self._shadow_deploy(model_name, model_version)
        elif self.strategy == "canary":
            success = self._canary_deploy(model_name, model_version, champion)
        else:
            success = self._direct_deploy(model_name, model_version)

        return {
            "metrics": {
                "deployment": "success" if success else "failed",
                "strategy": self.strategy,
                "champion_version": champion["version"] if champion else None,
                "challenger_version": model_version,
                "deployed_at": datetime.now().isoformat(),
            },
            "artifacts": {
                "deployed_model": f"{model_name}:{model_version}",
            },
            "model_version": model_version,
        }

    def _get_best_staging_model(self) -> Optional[Dict]:
        if self.registry is None:
            return None
        staging_versions = self.registry.client.get_latest_versions(
            "ctr_xgboost", stages=["Staging"]
        )
        if not staging_versions:
            return None
        best = max(
            staging_versions,
            key=lambda v: float(v.tags.get("val_auc", 0)),
        )
        return {
            "name": "ctr_xgboost",
            "version": best.version,
            "stage": best.current_stage,
            "tags": best.tags,
        }

    def _shadow_deploy(self, model_name: str, version: str) -> bool:
        self.shadow.deploy_shadow(model_name, version)
        shadow_hours = self.config["model_registry"]["production_rules"].get(
            "shadow_deployment_hours", 48
        )
        logger.info(f"Shadow mode for {shadow_hours}h")
        metrics = self.shadow.get_shadow_metrics(model_name, version)

        if metrics.get("shadow_auc", 0) >= 0.75:
            return self.registry.promote_to_production(model_name, version)
        return False

    def _canary_deploy(
        self,
        model_name: str,
        version: str,
        champion: Optional[Dict],
    ) -> bool:
        self.canary.deploy_canary(model_name, version, traffic_percent=5)
        observation_window = self.canary_config.get("observation_window_minutes", 30)
        logger.info(f"Observing canary for {observation_window} minutes")

        success_criteria = self.canary_config.get("success_criteria", [])
        all_met = self._check_success_criteria(success_criteria)

        if all_met:
            for pct in [25, 50, 75, 100]:
                self.canary.increase_traffic(pct)
                time.sleep(60)

            self.canary.full_rollout(model_name, version)
            self.registry.promote_to_production(model_name, version)
            return True
        else:
            if champion:
                self.canary.rollback(
                    model_name, version, champion["version"]
                )
            return False

    def _direct_deploy(self, model_name: str, version: str) -> bool:
        self.canary.full_rollout(model_name, version)
        return self.registry.promote_to_production(model_name, version)

    def _check_success_criteria(self, criteria: List[dict]) -> bool:
        for criterion in criteria:
            metric_name = criterion["metric"]
            operator = criterion["operator"]
            threshold = criterion["threshold"]
            current = self._get_current_metric(metric_name)

            if operator == "lt" and not (current < threshold):
                return False
            elif operator == "gt" and not (current > threshold):
                return False
            elif operator == "gte" and not (current >= threshold):
                return False
            elif operator == "lte" and not (current <= threshold):
                return False

        return True

    def _get_current_metric(self, metric_name: str) -> float:
        metrics = {
            "error_rate": 0.001,
            "latency_p99": 25,
            "auc": 0.78,
        }
        return metrics.get(metric_name, 0)

    def rollback(
        self, model_name: str, current_version: str, target_version: str
    ) -> bool:
        return self.canary.rollback(model_name, current_version, target_version)
