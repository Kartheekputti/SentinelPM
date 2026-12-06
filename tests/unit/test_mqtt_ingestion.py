"""Unit tests for real-time MQTT sensor ingestion pipeline."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.pipeline import Pipeline

from app.api.app import create_app
from app.api.dependencies import (
    reset_dependencies,
    set_alert_manager,
    set_database_manager,
    set_drift_detector,
    set_inference_service,
    set_model_explainer,
    set_monitoring_tracker,
)
from app.core.config import Settings
from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.explainability.explainer import ModelExplainer
from app.inference.service import InferenceService
from app.ingestion.mqtt_service import MqttIngestionService, extract_machine_id
from app.monitoring.alerts import AlertManager
from app.monitoring.drift import DriftDetector
from app.monitoring.reference import build_reference_data
from app.monitoring.tracker import MonitoringTracker
from app.registry.manager import ModelMetadata


def test_extract_machine_id_from_payload_and_topic() -> None:
    """Verify machine_id resolution prefers payload then MQTT topic."""
    assert extract_machine_id("sentinelpm/sensors/M1/telemetry", {"machine_id": "M99"}) == "M99"
    assert extract_machine_id("sentinelpm/sensors/M42/telemetry", {}) == "M42"


def test_mqtt_service_process_message_persists_and_tracks(
    sample_trained_rf: Pipeline, valid_frame
) -> None:
    """Verify MQTT message validation, scoring, monitoring, and DB persistence."""
    db = DatabaseManager("sqlite:///:memory:")
    db.init_db()
    repo = SentinelRepository(db)
    tracker = MonitoringTracker()
    metadata = ModelMetadata(
        model_name="random_forest",
        model_version="1.0.0",
        threshold=0.35,
        primary_metric="average_precision",
        cv_score=0.88,
        feature_names=["air_temperature_k"],
        artifact_path="dummy.joblib",
        created_at="2026-10-21T00:00:00Z",
    )
    inf_service = InferenceService(sample_trained_rf, metadata)

    mqtt_svc = MqttIngestionService(
        inference_provider=lambda: inf_service,
        tracker_provider=lambda: tracker,
        repository_provider=lambda: repo,
    )

    payload = json.dumps(
        {
            "Type": "M",
            "Air temperature [K]": 301.2,
            "Process temperature [K]": 310.8,
            "Rotational speed [rpm]": 1350,
            "Torque [Nm]": 58.5,
            "Tool wear [min]": 185,
        }
    ).encode("utf-8")

    output = mqtt_svc.process_message("sentinelpm/sensors/M14860/telemetry", payload)
    assert output["machine_id"] == "M14860"
    assert "failure_probability" in output["prediction"]

    stats = mqtt_svc.get_stats()
    assert stats["messages_processed"] == 1
    assert stats["messages_failed"] == 0
    assert stats["last_machine_id"] == "M14860"

    history = repo.list_predictions(machine_id="M14860", source="mqtt")
    assert len(history) == 1

    # Invalid payload increments messages_failed
    with pytest.raises(ValidationError):
        mqtt_svc.process_message("sentinelpm/sensors/M14860/telemetry", b'{"bad": "data"}')
    assert mqtt_svc.get_stats()["messages_failed"] == 1
    db.dispose()


def test_ingestion_http_endpoints(sample_trained_rf: Pipeline, valid_frame) -> None:
    """Verify /ingestion/telemetry and /ingestion/mqtt/status endpoints."""
    reset_dependencies()
    settings = Settings(database_url="sqlite:///:memory:", auth_enabled=False, mqtt_enabled=False)
    db = DatabaseManager(settings=settings)
    db.init_db()
    set_database_manager(db)

    metadata = ModelMetadata(
        model_name="random_forest",
        model_version="1.0.0",
        threshold=0.35,
        primary_metric="average_precision",
        cv_score=0.88,
        feature_names=["air_temperature_k"],
        artifact_path="dummy.joblib",
        created_at="2026-10-21T00:00:00Z",
    )
    set_inference_service(InferenceService(sample_trained_rf, metadata, settings=settings))
    set_model_explainer(
        ModelExplainer(sample_trained_rf, model_name="random_forest", model_version="1.0.0")
    )
    set_monitoring_tracker(MonitoringTracker())
    set_drift_detector(DriftDetector(build_reference_data(valid_frame)))
    set_alert_manager(AlertManager())

    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.post(
            "/ingestion/telemetry",
            json={
                "topic": "sentinelpm/sensors/M777/telemetry",
                "payload": {
                    "Type": "L",
                    "Air temperature [K]": 298.5,
                    "Process temperature [K]": 309.0,
                    "Rotational speed [rpm]": 1420,
                    "Torque [Nm]": 44.0,
                    "Tool wear [min]": 55,
                },
            },
        )
        assert resp.status_code == 200
        assert resp.json()["machine_id"] == "M777"

        status_resp = client.get("/ingestion/mqtt/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["messages_processed"] >= 1

    reset_dependencies()
