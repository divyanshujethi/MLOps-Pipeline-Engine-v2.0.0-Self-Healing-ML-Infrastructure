import logging
import time
from typing import Dict, List, Optional, Callable
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)


class TriggerCondition:
    def __init__(
        self,
        metric: str,
        operator: str,
        threshold: float,
        window_hours: int = 24,
    ):
        self.metric = metric
        self.operator = operator
        self.threshold = threshold
        self.window_hours = window_hours

    def evaluate(self, current_value: float) -> bool:
        if self.operator == "lt":
            return current_value < self.threshold
        elif self.operator == "gt":
            return current_value > self.threshold
        elif self.operator == "lte":
            return current_value <= self.threshold
        elif self.operator == "gte":
            return current_value >= self.threshold
        elif self.operator == "eq":
            return current_value == self.threshold
        return False


class TriggerRule:
    def __init__(
        self,
        name: str,
        conditions: List[TriggerCondition],
        logic: str = "any",
        cooldown_hours: int = 24,
    ):
        self.name = name
        self.conditions = conditions
        self.logic = logic
        self.cooldown_hours = cooldown_hours
        self.last_triggered: Optional[datetime] = None

    def should_trigger(self, metrics: Dict[str, float]) -> bool:
        if self.last_triggered:
            if datetime.now() - self.last_triggered < timedelta(hours=self.cooldown_hours):
                return False

        results = [c.evaluate(metrics.get(c.metric, 0)) for c in self.conditions]

        if self.logic == "all":
            return all(results)
        elif self.logic == "any":
            return any(results)
        return False

    def mark_triggered(self):
        self.last_triggered = datetime.now()


class RetrainingTriggerEngine:
    def __init__(self, config: dict):
        self.config = config
        self.metrics_window: Dict[str, List[dict]] = {}
        self.rules: List[TriggerRule] = []
        self._build_rules()

    def _build_rules(self):
        training_config = self.config["pipelines"]["training"]["trigger"]
        conditions_config = training_config.get("conditions", [])
        rules_map: Dict[str, List[TriggerCondition]] = {}

        for cond in conditions_config:
            rule_name = f"{cond['metric']}_{cond['operator']}_{cond['threshold']}"
            if rule_name not in rules_map:
                rules_map[rule_name] = []
            rules_map[rule_name].append(
                TriggerCondition(
                    metric=cond["metric"],
                    operator=cond["operator"],
                    threshold=cond["threshold"],
                    window_hours=cond.get("window", 24),
                )
            )

        for rule_name, conditions in rules_map.items():
            self.rules.append(
                TriggerRule(
                    name=rule_name,
                    conditions=conditions,
                    logic="any",
                    cooldown_hours=training_config.get("cooldown_hours", 24),
                )
            )

    def ingest_metric(self, metric_name: str, value: float, timestamp: Optional[datetime] = None):
        if metric_name not in self.metrics_window:
            self.metrics_window[metric_name] = []
        self.metrics_window[metric_name].append({
            "value": value,
            "timestamp": timestamp or datetime.now(),
        })
        self._prune_old(metric_name)

    def _prune_old(self, metric_name: str, max_age_hours: int = 168):
        cutoff = datetime.now() - timedelta(hours=max_age_hours)
        self.metrics_window[metric_name] = [
            m for m in self.metrics_window[metric_name]
            if m["timestamp"] > cutoff
        ]

    def get_current_metric_value(self, metric_name: str) -> Optional[float]:
        values = self.metrics_window.get(metric_name, [])
        if not values:
            return None

        config = self.config["pipelines"]["training"]["trigger"]
        window_hours = 24
        for cond in config.get("conditions", []):
            if cond["metric"] == metric_name:
                window_hours = cond.get("window", 24)
                break

        cutoff = datetime.now() - timedelta(hours=window_hours)
        recent = [m for m in values if m["timestamp"] > cutoff]
        if not recent:
            return None
        return recent[-1]["value"]

    def check_triggers(self) -> List[str]:
        triggered = []
        for rule in self.rules:
            metrics = {}
            for cond in rule.conditions:
                val = self.get_current_metric_value(cond.metric)
                if val is not None:
                    metrics[cond.metric] = val

            if rule.should_trigger(metrics):
                triggered.append(rule.name)
                rule.mark_triggered()
                logger.info(f"Retraining triggered by rule: {rule.name}")

        return triggered

    def should_retrain(self) -> bool:
        triggered = self.check_triggers()
        if triggered:
            logger.info(f"Retraining required. Triggers: {triggered}")
            return True
        return False

    def evaluate_conditions(self) -> Dict[str, bool]:
        result = {}
        for condition in self.config["pipelines"]["training"]["trigger"].get("conditions", []):
            current = self.get_current_metric_value(condition["metric"])
            if current is not None:
                tc = TriggerCondition(
                    metric=condition["metric"],
                    operator=condition["operator"],
                    threshold=condition["threshold"],
                    window_hours=condition.get("window", 24),
                )
                result[condition["metric"]] = tc.evaluate(current)
        return result
