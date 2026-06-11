import pytest
from pipelines.orchestrator.pipeline_orchestrator import (
    PipelineOrchestrator,
    PipelineType,
    PipelineStatus,
)


class TestPipelineOrchestrator:
    @pytest.fixture
    def config(self):
        return {
            "orchestrator": {
                "storage": "sqlite:///test.db",
                "max_concurrent_runs": 3,
                "retry_max": 1,
                "retry_delay_seconds": 1,
                "alert_on_failure": False,
            },
            "pipelines": {},
            "monitoring": {},
        }

    def test_run_pipeline_success(self, config):
        orchestrator = PipelineOrchestrator(config)

        def handler(ctx):
            return {"metrics": {"accuracy": 0.95}, "artifacts": {}}

        orchestrator.register_pipeline(PipelineType.TRAINING, handler)
        run = orchestrator.run_pipeline(PipelineType.TRAINING)
        assert run.status == PipelineStatus.SUCCESS
        assert run.metrics["accuracy"] == 0.95

    def test_run_pipeline_failure(self, config):
        orchestrator = PipelineOrchestrator(config)

        def handler(ctx):
            raise ValueError("Test error")

        orchestrator.register_pipeline(PipelineType.DATA, handler)
        run = orchestrator.run_pipeline(PipelineType.DATA)
        assert run.status == PipelineStatus.FAILED
        assert "Test error" in run.error

    def test_run_full_pipeline(self, config):
        orchestrator = PipelineOrchestrator(config)

        def data_handler(ctx):
            return {"metrics": {"records": 100}, "artifacts": {}}

        def train_handler(ctx):
            return {"metrics": {"auc": 0.8}, "artifacts": {}}

        orchestrator.register_pipeline(PipelineType.DATA, data_handler)
        orchestrator.register_pipeline(PipelineType.TRAINING, train_handler)

        results = orchestrator.run_full_pipeline()
        assert PipelineType.DATA.value in results
        assert PipelineType.TRAINING.value in results
