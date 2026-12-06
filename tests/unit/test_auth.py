"""Unit and endpoint tests for JWT authentication and RBAC enforcement."""

from __future__ import annotations

from fastapi.testclient import TestClient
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
from app.auth.security import (
    create_access_token,
    decode_access_token,
    ensure_default_users,
    hash_password,
    verify_password,
)
from app.core.config import Settings
from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.explainability.explainer import ModelExplainer
from app.inference.service import InferenceService
from app.monitoring.alerts import AlertManager
from app.monitoring.drift import DriftDetector
from app.monitoring.reference import build_reference_data
from app.monitoring.tracker import MonitoringTracker
from app.registry.manager import ModelMetadata


def test_password_hashing_and_jwt_roundtrip() -> None:
    """Verify bcrypt hashing and JWT encoding/decoding."""
    hashed = hash_password("Secret#123")
    assert hashed != "Secret#123"
    assert verify_password("Secret#123", hashed) is True
    assert verify_password("WrongPass", hashed) is False

    settings = Settings(jwt_secret_key="unit-test-secret-with-at-least-32-bytes!")
    token = create_access_token(username="alice", role="operator", settings=settings)
    claims = decode_access_token(token, settings=settings)
    assert claims["sub"] == "alice"
    assert claims["role"] == "operator"


def test_rbac_enforcement_across_roles(sample_trained_rf: Pipeline, valid_frame) -> None:
    """Verify 401/403/200 responses across viewer, operator, and admin roles."""
    reset_dependencies()
    settings = Settings(
        auth_enabled=True,
        database_url="sqlite:///:memory:",
        jwt_secret_key="rbac-test-secret-with-at-least-32-bytes!",
    )
    db = DatabaseManager(settings=settings)
    db.init_db()
    repo = SentinelRepository(db)
    ensure_default_users(repo, settings)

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
    set_database_manager(db)
    set_inference_service(InferenceService(sample_trained_rf, metadata, settings=settings))
    set_model_explainer(
        ModelExplainer(sample_trained_rf, model_name="random_forest", model_version="1.0.0")
    )
    set_monitoring_tracker(MonitoringTracker())
    set_drift_detector(DriftDetector(build_reference_data(valid_frame)))
    set_alert_manager(AlertManager())

    app = create_app(settings=settings)
    sample_sensor = {
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
        "Type": "M",
    }

    with TestClient(app) as client:
        # Unauthenticated health is public, protected endpoint returns 401
        assert client.get("/health").status_code == 200
        assert client.get("/model/info").status_code == 401

        # Login as viewer
        v_resp = client.post(
            "/auth/token",
            json={
                "username": settings.default_viewer_username,
                "password": settings.default_viewer_password,
            },
        )
        assert v_resp.status_code == 200
        viewer_headers = {"Authorization": f"Bearer {v_resp.json()['access_token']}"}

        assert client.get("/model/info", headers=viewer_headers).status_code == 200
        assert client.get("/predictions/history", headers=viewer_headers).status_code == 200
        assert (
            client.post("/predict", json=sample_sensor, headers=viewer_headers).status_code == 403
        )

        # Login as operator
        o_resp = client.post(
            "/auth/token",
            json={
                "username": settings.default_operator_username,
                "password": settings.default_operator_password,
            },
        )
        assert o_resp.status_code == 200
        op_headers = {"Authorization": f"Bearer {o_resp.json()['access_token']}"}

        pred_resp = client.post(
            "/predict?machine_id=M-RBAC-1", json=sample_sensor, headers=op_headers
        )
        assert pred_resp.status_code == 200
        assert client.delete("/machines/M-RBAC-1", headers=op_headers).status_code == 403
        assert client.get("/auth/users", headers=op_headers).status_code == 403

        # Login as admin
        a_resp = client.post(
            "/auth/token",
            json={
                "username": settings.default_admin_username,
                "password": settings.default_admin_password,
            },
        )
        assert a_resp.status_code == 200
        admin_headers = {"Authorization": f"Bearer {a_resp.json()['access_token']}"}

        assert client.get("/auth/users", headers=admin_headers).status_code == 200
        assert client.delete("/machines/M-RBAC-1", headers=admin_headers).status_code == 204

    reset_dependencies()
