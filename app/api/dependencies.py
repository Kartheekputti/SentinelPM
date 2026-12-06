"""Dependency injection providers for SentinelPM FastAPI backend."""

from __future__ import annotations

import contextlib

from app.core.config import Settings, get_settings
from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.explainability.explainer import ModelExplainer
from app.inference.service import InferenceService
from app.ingestion.mqtt_service import MqttIngestionService
from app.monitoring.alerts import AlertManager
from app.monitoring.drift import DriftDetector
from app.monitoring.reference import get_default_reference_data
from app.monitoring.tracker import MonitoringTracker

_inference_service: InferenceService | None = None
_model_explainer: ModelExplainer | None = None
_monitoring_tracker: MonitoringTracker | None = None
_drift_detector: DriftDetector | None = None
_alert_manager: AlertManager | None = None
_database_manager: DatabaseManager | None = None
_mqtt_service: MqttIngestionService | None = None


def get_database_manager() -> DatabaseManager:
    """Return the global DatabaseManager singleton, initializing schema on first use."""
    global _database_manager
    if _database_manager is None:
        _database_manager = DatabaseManager(settings=get_settings())
        _database_manager.init_db()
    return _database_manager


def init_database_manager(settings: Settings) -> DatabaseManager:
    """Initialize global DatabaseManager with explicit Settings if not already set."""
    global _database_manager
    if _database_manager is None:
        _database_manager = DatabaseManager(settings=settings)
        _database_manager.init_db()
    return _database_manager


def set_database_manager(manager: DatabaseManager | None) -> None:
    """Override or reset the global DatabaseManager."""
    global _database_manager
    if _database_manager is not None and _database_manager is not manager:
        with contextlib.suppress(Exception):
            _database_manager.dispose()
    _database_manager = manager


def get_repository() -> SentinelRepository:
    """Return a repository bound to the active DatabaseManager."""
    return SentinelRepository(get_database_manager())


def get_monitoring_tracker() -> MonitoringTracker:
    """Return the global monitoring tracker singleton."""
    global _monitoring_tracker
    if _monitoring_tracker is None:
        _monitoring_tracker = MonitoringTracker()
    return _monitoring_tracker


def set_monitoring_tracker(tracker: MonitoringTracker | None) -> None:
    """Override or reset the global monitoring tracker."""
    global _monitoring_tracker
    _monitoring_tracker = tracker


def get_inference_service() -> InferenceService:
    """Return the global inference service singleton or load from registry."""
    global _inference_service
    if _inference_service is None:
        _inference_service = InferenceService.from_registry()
    return _inference_service


def set_inference_service(service: InferenceService | None) -> None:
    """Override or inject the inference service."""
    global _inference_service
    _inference_service = service


def get_model_explainer() -> ModelExplainer:
    """Return the global SHAP model explainer."""
    global _model_explainer
    if _model_explainer is None:
        service = get_inference_service()
        _model_explainer = ModelExplainer(
            service.pipeline,
            model_name=service.metadata.model_name,
            model_version=service.metadata.model_version,
        )
    return _model_explainer


def set_model_explainer(explainer: ModelExplainer | None) -> None:
    """Override or inject the model explainer."""
    global _model_explainer
    _model_explainer = explainer


def reload_model_services() -> None:
    """Hot-reload InferenceService and ModelExplainer from the approved registry."""
    set_inference_service(None)
    set_model_explainer(None)
    get_inference_service()
    get_model_explainer()


def get_drift_detector() -> DriftDetector:
    """Return the drift detector singleton initialized with reference data."""
    global _drift_detector
    if _drift_detector is None:
        settings = get_settings()
        ref = get_default_reference_data(settings)
        _drift_detector = DriftDetector(
            ref,
            pvalue_threshold=settings.drift_pvalue_threshold,
        )
    return _drift_detector


def set_drift_detector(detector: DriftDetector | None) -> None:
    """Override or inject the drift detector."""
    global _drift_detector
    _drift_detector = detector


def get_alert_manager() -> AlertManager:
    """Return the alert manager singleton."""
    global _alert_manager
    if _alert_manager is None:
        _alert_manager = AlertManager()
    return _alert_manager


def set_alert_manager(manager: AlertManager | None) -> None:
    """Override or inject the alert manager."""
    global _alert_manager
    _alert_manager = manager


def get_mqtt_service() -> MqttIngestionService:
    """Return the global MQTT ingestion service singleton."""
    global _mqtt_service
    if _mqtt_service is None:
        _mqtt_service = MqttIngestionService(
            settings=get_settings(),
            inference_provider=get_inference_service,
            tracker_provider=get_monitoring_tracker,
            repository_provider=get_repository,
        )
    return _mqtt_service


def init_mqtt_service(settings: Settings) -> MqttIngestionService:
    """Initialize global MQTT ingestion service with explicit Settings if not set."""
    global _mqtt_service
    if _mqtt_service is None:
        _mqtt_service = MqttIngestionService(
            settings=settings,
            inference_provider=get_inference_service,
            tracker_provider=get_monitoring_tracker,
            repository_provider=get_repository,
        )
    return _mqtt_service


def set_mqtt_service(service: MqttIngestionService | None) -> None:
    """Override or reset the global MQTT ingestion service."""
    global _mqtt_service
    if _mqtt_service is not None and _mqtt_service is not service:
        _mqtt_service.stop()
    _mqtt_service = service


def reset_dependencies() -> None:
    """Reset all dependency singletons to None (for testing isolation)."""
    set_mqtt_service(None)
    set_inference_service(None)
    set_model_explainer(None)
    set_monitoring_tracker(None)
    set_drift_detector(None)
    set_alert_manager(None)
    set_database_manager(None)
