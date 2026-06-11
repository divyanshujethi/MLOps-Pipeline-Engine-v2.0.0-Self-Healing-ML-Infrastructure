import pytest
from pipelines.orchestrator.trigger_engine import (
    RetrainingTriggerEngine,
    TriggerCondition,
    TriggerRule,
)


class TestTriggerCondition:
    def test_lt_true(self):
        c = TriggerCondition("auc", "lt", 0.75)
        assert c.evaluate(0.70) is True

    def test_lt_false(self):
        c = TriggerCondition("auc", "lt", 0.75)
        assert c.evaluate(0.80) is False

    def test_gt_true(self):
        c = TriggerCondition("psi", "gt", 0.2)
        assert c.evaluate(0.3) is True


class TestTriggerRule:
    def test_all_conditions_met(self):
        rule = TriggerRule(
            name="test",
            conditions=[
                TriggerCondition("auc", "lt", 0.75),
                TriggerCondition("psi", "gt", 0.2),
            ],
            logic="all",
        )
        assert rule.should_trigger({"auc": 0.70, "psi": 0.3}) is True

    def test_any_condition_met(self):
        rule = TriggerRule(
            name="test",
            conditions=[
                TriggerCondition("auc", "lt", 0.75),
                TriggerCondition("psi", "gt", 0.2),
            ],
            logic="any",
        )
        assert rule.should_trigger({"auc": 0.80, "psi": 0.3}) is True
        assert rule.should_trigger({"auc": 0.80, "psi": 0.1}) is False


class TestRetrainingTriggerEngine:
    @pytest.fixture
    def config(self):
        return {
            "pipelines": {
                "training": {
                    "trigger": {
                        "conditions": [
                            {"metric": "auc", "operator": "lt", "threshold": 0.75, "window": 24},
                            {"metric": "data_volume", "operator": "gt", "threshold": 1000000, "window": 168},
                        ],
                        "cooldown_hours": 0,
                    }
                }
            }
        }

    def test_should_retrain_auc_drop(self, config):
        engine = RetrainingTriggerEngine(config)
        engine.ingest_metric("auc", 0.72)
        assert engine.should_retrain() is True

    def test_should_not_retrain(self, config):
        engine = RetrainingTriggerEngine(config)
        engine.ingest_metric("auc", 0.80)
        assert engine.should_retrain() is False
