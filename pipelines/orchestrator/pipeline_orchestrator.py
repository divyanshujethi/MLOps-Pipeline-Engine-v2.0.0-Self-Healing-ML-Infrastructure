import logging
import time
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class PipelineStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    ROLLED_BACK = "rolled_back"


class PipelineType(Enum):
    DATA = "data_pipeline"
    FEATURE = "feature_pipeline"
    TRAINING = "training_pipeline"
    EVALUATION = "evaluation_pipeline"
    DEPLOYMENT = "deployment_pipeline"


@dataclass
class PipelineRun:
    run_id: str
    pipeline_type: PipelineType
    status: PipelineStatus = PipelineStatus.PENDING
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    error: Optional[str] = None
    triggered_by: str = "scheduler"
    model_version: Optional[str] = None


@dataclass
class PipelineContext:
    run: PipelineRun
    config: dict
    metadata_store: "MetadataStore"
    artifact_store: "ArtifactStore"


class MetadataStore:
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self._runs: Dict[str, PipelineRun] = {}

    def create_run(self, pipeline_type: PipelineType, config: dict) -> PipelineRun:
        run_id = f"{pipeline_type.value}_{int(time.time())}_{hash(str(config)) % 10000}"
        run = PipelineRun(
            run_id=run_id,
            pipeline_type=pipeline_type,
            config=config,
        )
        self._runs[run_id] = run
        self._persist(run)
        return run

    def update_run(self, run: PipelineRun):
        self._runs[run.run_id] = run
        self._persist(run)

    def get_run(self, run_id: str) -> Optional[PipelineRun]:
        return self._runs.get(run_id)

    def get_latest_runs(
        self, pipeline_type: Optional[PipelineType] = None, limit: int = 10
    ) -> List[PipelineRun]:
        runs = sorted(
            self._runs.values(),
            key=lambda r: r.started_at or datetime.min,
            reverse=True,
        )
        if pipeline_type:
            runs = [r for r in runs if r.pipeline_type == pipeline_type]
        return runs[:limit]

    def _persist(self, run: PipelineRun):
        pass


class ArtifactStore:
    def __init__(self, base_path: str):
        self.base_path = base_path

    def save_artifact(self, run_id: str, name: str, data: Any):
        import pickle, os
        path = f"{self.base_path}/{run_id}/{name}"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load_artifact(self, run_id: str, name: str) -> Any:
        import pickle
        path = f"{self.base_path}/{run_id}/{name}"
        with open(path, "rb") as f:
            return pickle.load(f)


class RetryStrategy:
    def __init__(self, max_retries: int = 2, delay_seconds: int = 300):
        self.max_retries = max_retries
        self.delay_seconds = delay_seconds

    def execute(self, fn: Callable, *args, **kwargs) -> Any:
        last_exception = None
        for attempt in range(1, self.max_retries + 2):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.warning(
                    f"Attempt {attempt}/{self.max_retries + 1} failed: {e}"
                )
                if attempt <= self.max_retries:
                    time.sleep(self.delay_seconds)
        raise last_exception


class PipelineOrchestrator:
    def __init__(self, config: dict):
        self.config = config
        self.metadata_store = MetadataStore(
            config["orchestrator"].get("storage", "sqlite:///mlops.db")
        )
        self.artifact_store = ArtifactStore("/tmp/mlops/artifacts")
        self.retry = RetryStrategy(
            max_retries=config["orchestrator"].get("retry_max", 2),
            delay_seconds=config["orchestrator"].get("retry_delay_seconds", 300),
        )
        self._pipeline_registry: Dict[PipelineType, Callable] = {}
        self.executor = ThreadPoolExecutor(
            max_workers=config["orchestrator"].get("max_concurrent_runs", 3)
        )

    def register_pipeline(self, pipeline_type: PipelineType, handler: Callable):
        self._pipeline_registry[pipeline_type] = handler

    def run_pipeline(
        self, pipeline_type: PipelineType, config: Optional[dict] = None
    ) -> PipelineRun:
        if pipeline_type not in self._pipeline_registry:
            raise ValueError(f"No handler registered for {pipeline_type}")

        run = self.metadata_store.create_run(pipeline_type, config or {})
        run.status = PipelineStatus.RUNNING
        run.started_at = datetime.now()
        self.metadata_store.update_run(run)

        logger.info(f"Starting {pipeline_type.value} run [{run.run_id}]")

        try:
            context = PipelineContext(
                run=run,
                config=self.config,
                metadata_store=self.metadata_store,
                artifact_store=self.artifact_store,
            )

            result = self.retry.execute(
                self._pipeline_registry[pipeline_type], context
            )

            run.status = PipelineStatus.SUCCESS
            run.metrics = result.get("metrics", {})
            run.artifacts = result.get("artifacts", {})
            run.model_version = result.get("model_version")
            logger.info(
                f"Completed {pipeline_type.value} [{run.run_id}] "
                f"in {(datetime.now() - run.started_at).total_seconds():.1f}s"
            )

        except Exception as e:
            run.status = PipelineStatus.FAILED
            run.error = str(e)
            logger.error(f"Failed {pipeline_type.value} [{run.run_id}]: {e}")

        run.completed_at = datetime.now()
        self.metadata_store.update_run(run)
        return run

    def run_async(
        self, pipeline_type: PipelineType, config: Optional[dict] = None
    ):
        return self.executor.submit(self.run_pipeline, pipeline_type, config)

    def run_full_pipeline(self, config: Optional[dict] = None) -> Dict[str, PipelineRun]:
        results = {}
        pipeline_order = [
            PipelineType.DATA,
            PipelineType.FEATURE,
            PipelineType.TRAINING,
            PipelineType.EVALUATION,
            PipelineType.DEPLOYMENT,
        ]
        for pt in pipeline_order:
            if pt in self._pipeline_registry:
                results[pt.value] = self.run_pipeline(pt, config)
                if results[pt.value].status == PipelineStatus.FAILED:
                    logger.error(f"Pipeline stopped at {pt.value}")
                    break
        return results

    def get_pipeline_status(self, run_id: str) -> Optional[PipelineRun]:
        return self.metadata_store.get_run(run_id)

    def get_recent_runs(
        self, pipeline_type: Optional[PipelineType] = None, limit: int = 10
    ) -> List[PipelineRun]:
        return self.metadata_store.get_latest_runs(pipeline_type, limit)


class DagsterPipelineAdapter:
    def __init__(self, orchestrator: PipelineOrchestrator):
        self.orchestrator = orchestrator

    def build_dagster_jobs(self):
        from dagster import job, op, Out, In, Nothing

        @op
        def run_data_pipeline(context):
            run = self.orchestrator.run_pipeline(PipelineType.DATA)
            return run.run_id

        @op
        def run_feature_pipeline(context, data_run_id: str):
            run = self.orchestrator.run_pipeline(PipelineType.FEATURE)
            return run.run_id

        @op
        def run_training_pipeline(context, feature_run_id: str):
            run = self.orchestrator.run_pipeline(PipelineType.TRAINING)
            return run.run_id

        @op
        def run_evaluation_pipeline(context, training_run_id: str):
            run = self.orchestrator.run_pipeline(PipelineType.EVALUATION)
            return run.run_id

        @op
        def run_deployment_pipeline(context, evaluation_run_id: str):
            run = self.orchestrator.run_pipeline(PipelineType.DEPLOYMENT)
            return run.run_id

        @job
        def mlops_full_pipeline():
            data_id = run_data_pipeline()
            feature_id = run_feature_pipeline(data_id)
            training_id = run_training_pipeline(feature_id)
            eval_id = run_evaluation_pipeline(training_id)
            run_deployment_pipeline(eval_id)

        return mlops_full_pipeline
