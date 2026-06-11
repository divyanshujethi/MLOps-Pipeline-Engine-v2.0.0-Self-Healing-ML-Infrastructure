import logging
import json
import os
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"
    CRITICAL = "critical"


class AlertChannel(Enum):
    SLACK = "slack"
    PAGERDUTY = "pagerduty"
    EMAIL = "email"
    LOG = "log"


class Alert:
    def __init__(
        self,
        title: str,
        message: str,
        level: AlertLevel = AlertLevel.WARN,
        source: str = "mlops-pipeline",
        metadata: Optional[Dict] = None,
    ):
        self.title = title
        self.message = message
        self.level = level
        self.source = source
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()
        self.alert_id = f"{source}_{int(datetime.now().timestamp())}"


class AlertHistory:
    def __init__(self, max_size: int = 1000):
        self.alerts: List[Alert] = []
        self.max_size = max_size

    def add(self, alert: Alert):
        self.alerts.append(alert)
        if len(self.alerts) > self.max_size:
            self.alerts.pop(0)

    def get_recent(self, n: int = 10, level: Optional[AlertLevel] = None) -> List[Alert]:
        filtered = self.alerts
        if level:
            filtered = [a for a in filtered if a.level == level]
        return filtered[-n:]

    def get_summary(self) -> Dict:
        counts = {}
        for level in AlertLevel:
            counts[level.value] = sum(1 for a in self.alerts if a.level == level)
        return {
            "total": len(self.alerts),
            "by_level": counts,
            "last_alert": self.alerts[-1].title if self.alerts else None,
        }


class SlackNotifier:
    def __init__(self, webhook_url: str, channel: str = "#mlops-alerts"):
        self.webhook_url = webhook_url
        self.channel = channel

    def send(self, alert: Alert) -> bool:
        color_map = {
            AlertLevel.INFO: "#36a64f",
            AlertLevel.WARN: "#FFA500",
            AlertLevel.ERROR: "#FF0000",
            AlertLevel.CRITICAL: "#8B0000",
        }
        blocks = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"[{alert.level.value.upper()}] {alert.title}"},
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": alert.message},
            },
            {
                "type": "context",
                "elements": [
                    {"type": "mrkdwn", "text": f"*Source:* {alert.source} | *Time:* {alert.timestamp}"},
                ],
            },
        ]

        payload = {
            "channel": self.channel,
            "attachments": [{
                "color": color_map.get(alert.level, "#36a64f"),
                "blocks": blocks,
            }],
        }

        try:
            import requests
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=5,
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Slack notification failed: {e}")
            return False


class PagerDutyNotifier:
    def __init__(self, integration_key: str, severity_map: Optional[Dict] = None):
        self.integration_key = integration_key
        self.severity_map = severity_map or {
            "error": "critical",
            "warn": "warning",
            "info": "info",
        }

    def send(self, alert: Alert) -> bool:
        severity = self.severity_map.get(alert.level.value, "info")
        payload = {
            "routing_key": self.integration_key,
            "event_action": "trigger",
            "payload": {
                "summary": f"[{alert.level.value.upper()}] {alert.title}: {alert.message[:200]}",
                "severity": severity,
                "source": alert.source,
                "timestamp": alert.timestamp,
                "custom_details": alert.metadata,
            },
        }
        try:
            import requests
            response = requests.post(
                "https://events.pagerduty.com/v2/enqueue",
                json=payload,
                timeout=5,
            )
            return response.status_code == 202
        except Exception as e:
            logger.error(f"PagerDuty notification failed: {e}")
            return False


class EmailNotifier:
    def __init__(self, smtp_host: str, recipients: List[str]):
        self.smtp_host = smtp_host
        self.recipients = recipients

    def send(self, alert: Alert) -> bool:
        logger.info(f"Email alert to {self.recipients}: {alert.title}")
        return True


class LogNotifier:
    def send(self, alert: Alert) -> bool:
        log_map = {
            AlertLevel.INFO: logger.info,
            AlertLevel.WARN: logger.warning,
            AlertLevel.ERROR: logger.error,
            AlertLevel.CRITICAL: logger.critical,
        }
        log_fn = log_map.get(alert.level, logger.info)
        log_fn(f"[{alert.source}] {alert.title}: {alert.message}")
        return True


class AlertManager:
    def __init__(self, config: dict):
        self.config = config
        self.history = AlertHistory()
        self.channels: Dict[AlertChannel, Any] = {}
        self._init_channels()

    def _init_channels(self):
        alert_config = self.config.get("alerts", {})
        channels_config = self.config["monitoring"]["performance"].get("alert_channels", ["log"])

        for channel_name in channels_config:
            if channel_name == "slack":
                webhook = alert_config.get("slack", {}).get("webhook_url", os.getenv("SLACK_WEBHOOK_URL", ""))
                channel = alert_config.get("slack", {}).get("channel", "#mlops-alerts")
                if webhook:
                    self.channels[AlertChannel.SLACK] = SlackNotifier(webhook, channel)
            elif channel_name == "pagerduty":
                key = alert_config.get("pagerduty", {}).get("integration_key", os.getenv("PAGERDUTY_KEY", ""))
                severity_map = alert_config.get("pagerduty", {}).get("severity_map")
                if key:
                    self.channels[AlertChannel.PAGERDUTY] = PagerDutyNotifier(key, severity_map)
            elif channel_name == "email":
                smtp = alert_config.get("email", {}).get("smtp_host", "")
                recipients = alert_config.get("email", {}).get("recipients", [])
                if smtp and recipients:
                    self.channels[AlertChannel.EMAIL] = EmailNotifier(smtp, recipients)

        self.channels[AlertChannel.LOG] = LogNotifier()

    def send_alert(
        self,
        level: str,
        title: str,
        message: str,
        source: str = "mlops-pipeline",
        metadata: Optional[Dict] = None,
    ):
        try:
            alert_level = AlertLevel(level)
        except ValueError:
            alert_level = AlertLevel.WARN

        alert = Alert(
            title=title,
            message=message,
            level=alert_level,
            source=source,
            metadata=metadata,
        )

        self.history.add(alert)

        for channel in self.channels.values():
            try:
                channel.send(alert)
            except Exception as e:
                logger.error(f"Failed to send alert via {channel.__class__.__name__}: {e}")

    def get_alert_history(self, n: int = 10) -> List[Alert]:
        return self.history.get_recent(n)

    def get_summary(self) -> Dict:
        return self.history.get_summary()
