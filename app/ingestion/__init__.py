"""Real-time industrial sensor ingestion via MQTT."""

from app.ingestion.mqtt_service import IngestionStats, MqttIngestionService

__all__ = ["IngestionStats", "MqttIngestionService"]
