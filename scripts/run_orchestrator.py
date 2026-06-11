#!/usr/bin/env python3
import argparse
import logging
import yaml
import sys
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="MLOps Pipeline Orchestrator")
    parser.add_argument("--config", default="config/pipeline_config.yaml")
    parser.add_argument("--full-pipeline", action="store_true", help="Run all stages")
    parser.add_argument("--stage", choices=["data", "feature", "train", "eval", "deploy"],
                        help="Run single stage")
    parser.add_argument("--model-type", default="xgboost", choices=["xgboost", "lightgbm", "lr"])
    parser.add_argument("--optimize-hp", action="store_true", help="Run hyperparameter optimization")
    parser.add_argument("--force-retrain", action="store_true", help="Skip trigger checks")
    parser.add_argument("--serve", action="store_true", help="Start API server")

    args = parser.parse_args()

    from pipelines.orchestrator.pipeline_orchestrator import (
        PipelineOrchestrator, PipelineType,
    )
    from pipelines.orchestrator.trigger_engine import RetrainingTriggerEngine

    with open(args.config) as f:
        config = yaml.safe_load(f)

    orchestrator = PipelineOrchestrator(config)

    if args.serve:
        logger.info("Starting serving API...")
        import uvicorn
        uvicorn.run("serving.serving_api:app", host="0.0.0.0", port=8080, workers=4)
        return

    if args.full_pipeline:
        logger.info("Running full MLOps pipeline...")
        from pipelines.data_pipeline.data_ingestion import DataIngestionPipeline
        from pipelines.feature_pipeline.feature_engineering import FeaturePipeline
        from pipelines.training_pipeline.training_pipeline import TrainingPipeline
        from pipelines.evaluation_pipeline.evaluation_pipeline import EvaluationPipeline
        from pipelines.deployment_pipeline.deployment_pipeline import DeploymentPipeline

        orchestrator.register_pipeline(PipelineType.DATA, DataIngestionPipeline(config))
        orchestrator.register_pipeline(PipelineType.FEATURE, FeaturePipeline(config))
        orchestrator.register_pipeline(PipelineType.TRAINING, TrainingPipeline(config))
        orchestrator.register_pipeline(PipelineType.EVALUATION, EvaluationPipeline(config))
        orchestrator.register_pipeline(PipelineType.DEPLOYMENT, DeploymentPipeline(config))

        results = orchestrator.run_full_pipeline({"optimize_hp": args.optimize_hp})
        for pipe_name, run in results.items():
            status = "✓" if run.status.value == "success" else "✗"
            logger.info(f"  {status} {pipe_name}: {run.status.value}")
        return

    if args.stage:
        stage_map = {
            "data": (PipelineType.DATA, "pipelines.data_pipeline.data_ingestion.DataIngestionPipeline"),
            "feature": (PipelineType.FEATURE, "pipelines.feature_pipeline.feature_engineering.FeaturePipeline"),
            "train": (PipelineType.TRAINING, "pipelines.training_pipeline.training_pipeline.TrainingPipeline"),
            "eval": (PipelineType.EVALUATION, "pipelines.evaluation_pipeline.evaluation_pipeline.EvaluationPipeline"),
            "deploy": (PipelineType.DEPLOYMENT, "pipelines.deployment_pipeline.deployment_pipeline.DeploymentPipeline"),
        }
        import importlib
        pipe_type, module_path = stage_map[args.stage]
        mod_name, cls_name = module_path.rsplit(".", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)

        orchestrator.register_pipeline(pipe_type, cls(config))
        run = orchestrator.run_pipeline(pipe_type, {
            "model_type": args.model_type,
            "optimize_hp": args.optimize_hp,
        })
        logger.info(f"Stage '{args.stage}': {run.status.value}")
        if run.metrics:
            logger.info(f"Metrics: {run.metrics}")


if __name__ == "__main__":
    main()
