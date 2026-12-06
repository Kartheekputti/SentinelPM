"""MQTT real-time sensor telemetry ingestion service."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import paho.mqtt.client as mqtt

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import SentinelRepository
from app.inference.schemas import PredictionResult, SensorRecord
from app.inference.service import InferenceService
from app.monitoring.tracker import MonitoringTracker

logger = get_logger(__name__)


@dataclass
class IngestionStats:
    """Runtime statistics for MQTT sensor ingestion."""

    enabled: bool = False
    connected: bool = False
    broker_host: str = "localhost"
    broker_port: int = 1883
    topic: str = "sentinelpm/sensors/+/telemetry"
    messages_received: int = 0
    messages_processed: int = 0
    messages_failed: int = 0
    last_message_at: str | None = None
    last_machine_id: str | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "connected": self.connected,
            "broker_host": self.broker_host,
            "broker_port": self.broker_port,
            "topic": self.topic,
            "messages_received": self.messages_received,
            "messages_processed": self.messages_processed,
            "messages_failed": self.messages_failed,
            "last_message_at": self.last_message_at,
            "last_machine_id": self.last_machine_id,
            "last_error": self.last_error,
        }


def extract_machine_id(topic: str, payload_dict: dict[str, Any]) -> str:
    """Resolve machine_id from payload or MQTT topic ``sentinelpm/sensors/<id>/telemetry``."""
    raw_id = payload_dict.get("machine_id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()

    parts = [part for part in topic.split("/") if part]
    if len(parts) >= 3 and parts[0] == "sentinelpm" and parts[1] == "sensors":
        return parts[2]
    if len(parts) >= 2:
        return parts[-2]
    return "M-MQTT-001"


class MqttIngestionService:
    """Subscribes to MQTT sensor topics and routes telemetry into inference & PostgreSQL."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        inference_provider: Callable[[], InferenceService] | None = None,
        tracker_provider: Callable[[], MonitoringTracker] | None = None,
        repository_provider: Callable[[], SentinelRepository | None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._inference_provider = inference_provider
        self._tracker_provider = tracker_provider
        self._repository_provider = repository_provider
        self._lock = threading.Lock()
        self._client: mqtt.Client | None = None
        self.stats = IngestionStats(
            enabled=self.settings.mqtt_enabled,
            broker_host=self.settings.mqtt_broker_host,
            broker_port=self.settings.mqtt_broker_port,
            topic=self.settings.mqtt_topic,
        )

    def start(self) -> bool:
        """Start background MQTT subscriber loop if enabled."""
        if not self.settings.mqtt_enabled:
            logger.info("MQTT ingestion disabled via configuration.")
            return False

        try:
            client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.settings.mqtt_client_id,
            )
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            client.connect_async(
                self.settings.mqtt_broker_host,
                self.settings.mqtt_broker_port,
                keepalive=60,
            )
            client.loop_start()
            self._client = client
            logger.info(
                "Started MQTT ingestion loop targeting %s:%s (%s).",
                self.settings.mqtt_broker_host,
                self.settings.mqtt_broker_port,
                self.settings.mqtt_topic,
            )
            return True
        except Exception as exc:
            with self._lock:
                self.stats.last_error = str(exc)
            logger.warning("Could not initialize MQTT client: %s", exc)
            return False

    def stop(self) -> None:
        """Gracefully stop MQTT background loop."""
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception as exc:
                logger.debug("Error stopping MQTT client: %s", exc)
            finally:
                self._client = None
                with self._lock:
                    self.stats.connected = False

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        if reason_code == 0:
            client.subscribe(self.settings.mqtt_topic)
            with self._lock:
                self.stats.connected = True
                self.stats.last_error = None
            logger.info("Connected to MQTT broker and subscribed to %s.", self.settings.mqtt_topic)
        else:
            with self._lock:
                self.stats.connected = False
                self.stats.last_error = f"MQTT connect returned reason_code={reason_code}"
            logger.warning("MQTT connection failed with reason_code=%s", reason_code)

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        disconnect_flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        with self._lock:
            self.stats.connected = False

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            self.process_message(msg.topic, msg.payload)
        except Exception as exc:
            logger.warning("Failed processing MQTT message on %s: %s", msg.topic, exc)

    def process_message(
        self,
        topic: str,
        payload: bytes | str | dict[str, Any],
    ) -> dict[str, Any]:
        """Validate, score, monitor, and persist a single telemetry payload."""
        with self._lock:
            self.stats.messages_received += 1

        try:
            if isinstance(payload, bytes):
                raw_dict = json.loads(payload.decode("utf-8"))
            elif isinstance(payload, str):
                raw_dict = json.loads(payload)
            elif isinstance(payload, dict):
                raw_dict = dict(payload)
            else:
                msg = f"Unsupported payload type: {type(payload).__name__}"
                raise ValueError(msg)

            if not isinstance(raw_dict, dict):
                msg = "Telemetry payload must be a JSON object."
                raise ValueError(msg)

            machine_id = extract_machine_id(topic, raw_dict)
            sensor_payload = {k: v for k, v in raw_dict.items() if k != "machine_id"}
            record = SensorRecord.model_validate(sensor_payload)

            if self._inference_provider is None:
                msg = "Inference provider is not configured for MQTT ingestion."
                raise RuntimeError(msg)

            service = self._inference_provider()
            result: PredictionResult = service.predict_single(record)

            if self._tracker_provider is not None:
                tracker = self._tracker_provider()
                tracker.record_model_usage(result.model_version)
                tracker.record_prediction(result.failure_probability, result.predicted_failure)
                tracker.record_sensor_telemetry(record.to_raw_dict())

            repo = self._repository_provider() if self._repository_provider else None
            if repo is not None:
                repo.save_prediction(
                    record=record,
                    result=result,
                    machine_id=machine_id,
                    source="mqtt",
                    created_by="mqtt-ingestor",
                )

            now_iso = datetime.now(UTC).isoformat()
            with self._lock:
                self.stats.messages_processed += 1
                self.stats.last_message_at = now_iso
                self.stats.last_machine_id = machine_id
                self.stats.last_error = None

            return {
                "machine_id": machine_id,
                "prediction": result.model_dump(),
            }

        except Exception as exc:
            with self._lock:
                self.stats.messages_failed += 1
                self.stats.last_error = str(exc)
            raise

    def get_stats(self) -> dict[str, Any]:
        """Return thread-safe snapshot of ingestion metrics."""
        with self._lock:
            return self.stats.to_dict()
