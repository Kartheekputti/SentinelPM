"""API request and response schemas for SentinelPM REST backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.explainability.explainer import FeatureContribution
from app.inference.schemas import PredictionResult, SensorRecord


class ErrorDetail(BaseModel):
    """Structured error details."""

    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Standardized error envelope across all endpoints."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["healthy"] = "healthy"
    service: str = "sentinelpm-api"
    timestamp: str


class ReadyResponse(BaseModel):
    """Readiness probe response indicating model availability."""

    status: Literal["ready", "not_ready"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    """Non-sensitive model metadata and threshold configuration."""

    model_name: str
    model_version: str
    primary_metric: str
    cv_score: float | None
    decision_threshold: float
    risk_threshold_low: float
    feature_names: list[str]
    created_at: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request payload."""

    records: list[SensorRecord] = Field(
        ...,
        min_length=1,
        description="Collection of sensor telemetry observations.",
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    count: int
    model_version: str
    predictions: list[PredictionResult]


class ExplainRequest(BaseModel):
    """Payload for SHAP attribution explanation."""

    record: SensorRecord
    prediction_id: str | None = None
    top_n: int = Field(default=3, ge=1, le=10)


class ExplainResponse(BaseModel):
    """SHAP explanation response with attribution breakdown and narrative summary."""

    prediction_id: str | None
    model_name: str
    model_version: str
    predicted_probability: float
    base_value: float
    contributions: list[FeatureContribution]
    top_risk_drivers: list[FeatureContribution]
    top_risk_mitigators: list[FeatureContribution]
    summary_text: str
    causality_disclaimer: str


class MonitoringSummaryResponse(BaseModel):
    """Unified telemetry, drift detection and alert status response."""

    telemetry: dict[str, Any]
    drift_report: dict[str, Any] | None = None
    active_alerts: list[dict[str, Any]]


# ----------------------------------------------------------------------
# Authentication & RBAC Schemas
# ----------------------------------------------------------------------
class LoginRequest(BaseModel):
    """Username and password credentials for JWT token issuance."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1)


class TokenResponse(BaseModel):
    """JWT Bearer token response."""

    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class UserCreateRequest(BaseModel):
    """Admin request payload to register a new RBAC user."""

    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    role: Literal["viewer", "operator", "admin"] = "viewer"


class UserResponse(BaseModel):
    """Public user profile representation without credentials."""

    id: int | None = None
    username: str
    email: str | None = None
    role: str
    is_active: bool = True
    created_at: str | None = None


# ----------------------------------------------------------------------
# Machines & Prediction History Schemas
# ----------------------------------------------------------------------
class MachineUpsertRequest(BaseModel):
    """Payload to register or update an industrial machine record."""

    machine_id: str = Field(..., min_length=1, max_length=64)
    name: str | None = Field(default=None, max_length=128)
    machine_type: Literal["L", "M", "H"] = "M"
    location: str = Field(default="Factory Floor A", max_length=128)
    status: Literal["operational", "maintenance", "warning", "offline"] = "operational"


class MachineResponse(BaseModel):
    """Persisted industrial machine record."""

    id: int
    machine_id: str
    name: str
    machine_type: str
    location: str
    status: str
    last_risk_level: str | None = None
    last_seen_at: str | None = None
    created_at: str | None = None


class PredictionHistoryResponse(BaseModel):
    """List of persisted prediction history records."""

    count: int
    items: list[dict[str, Any]]


# ----------------------------------------------------------------------
# Automated Retraining & MQTT Ingestion Schemas
# ----------------------------------------------------------------------
class RetrainRequest(BaseModel):
    """Request to trigger automated model retraining."""

    trigger_reason: str = Field(default="manual", max_length=64)
    force: bool = False
    fast: bool = True


class RetrainResponse(BaseModel):
    """Outcome of an automated retraining run."""

    run_id: str
    trigger_reason: str
    status: str
    previous_model: str | None = None
    new_model: str | None = None
    previous_cv_score: float | None = None
    new_cv_score: float | None = None
    promoted: bool
    message: str


class MqttTelemetryIngestRequest(BaseModel):
    """Payload to simulate or inject an MQTT telemetry event through the ingestion pipeline."""

    topic: str = Field(default="sentinelpm/sensors/M14860/telemetry", max_length=255)
    payload: dict[str, Any]
