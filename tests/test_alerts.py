import pytest
from monitoring.alerts.alert_manager import (
    AlertManager,
    Alert,
    AlertLevel,
    AlertHistory,
)


class TestAlertHistory:
    def test_add_and_retrieve(self):
        history = AlertHistory(max_size=10)
        alert = Alert("test", "message", AlertLevel.WARN)
        history.add(alert)
        recent = history.get_recent(10)
        assert len(recent) == 1
        assert recent[0].title == "test"

    def test_max_size(self):
        history = AlertHistory(max_size=2)
        for i in range(5):
            history.add(Alert(f"alert_{i}", "msg"))
        assert len(history.alerts) == 2


class TestAlertManager:
    @pytest.fixture
    def config(self):
        return {
            "monitoring": {"performance": {"alert_channels": ["log"]}},
            "alerts": {},
        }

    def test_send_alert(self, config):
        mgr = AlertManager(config)
        mgr.send_alert("warn", "Test Alert", "This is a test")
        summary = mgr.get_summary()
        assert summary["total"] == 1
