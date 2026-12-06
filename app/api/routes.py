"""FastAPI route definitions for SentinelPM API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request, status

from app.api.dependencies import (
    get_alert_manager,
    get_drift_detector,
    get_inference_service,
    get_model_explainer,
    get_monitoring_tracker,
    get_mqtt_service,
    get_repository,
    reload_model_services,
)
from app.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    LoginRequest,
    MachineResponse,
    MachineUpsertRequest,
    ModelInfoResponse,
    MonitoringSummaryResponse,
    MqttTelemetryIngestRequest,
    PredictionHistoryResponse,
    ReadyResponse,
    RetrainRequest,
    RetrainResponse,
    TokenResponse,
    UserCreateRequest,
    UserResponse,
)
from app.auth.security import (
    ROLE_ADMIN,
    ROLE_OPERATOR,
    ROLE_VIEWER,
    AuthenticatedUser,
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import SentinelRepository
from app.explainability.explainer import ModelExplainer
from app.inference.schemas import PredictionResult, SensorRecord
from app.inference.service import InferenceService
from app.ingestion.mqtt_service import MqttIngestionService
from app.monitoring.alerts import AlertManager
from app.monitoring.drift import DriftDetector
from app.monitoring.tracker import MonitoringTracker
from app.training.retrainer import AutoRetrainer

logger = get_logger(__name__)

router = APIRouter()


def _get_active_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    return app_settings if isinstance(app_settings, Settings) else get_settings()


# ----------------------------------------------------------------------
# Health & Model Metadata
# ----------------------------------------------------------------------
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Confirm that the application process is running and responding.",
)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service="sentinelpm-api",
        timestamp=datetime.now(UTC).isoformat(),
    )


@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    description="Report whether the approved model and dependencies are ready to serve predictions.",
)
def readiness_probe() -> ReadyResponse:
    try:
        service = get_inference_service()
        return ReadyResponse(
            status="ready",
            model_loaded=True,
            model_name=service.metadata.model_name,
            model_version=service.metadata.model_version,
        )
    except Exception as exc:
        logger.warning("Readiness probe check failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "not_ready", "model_loaded": False, "message": str(exc)},
        ) from exc


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Model metadata",
    description="Retrieve non-sensitive metadata for the loaded approved model version.",
)
def model_info(
    service: Annotated[InferenceService, Depends(get_inference_service)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
) -> ModelInfoResponse:
    info = service.get_model_info()
    return ModelInfoResponse(
        model_name=info["model_name"],
        model_version=info["model_version"],
        primary_metric=info["primary_metric"],
        cv_score=info["cv_score"],
        decision_threshold=info["decision_threshold"],
        risk_threshold_low=info["risk_threshold_low"],
        feature_names=info["feature_names"],
        created_at=info["created_at"],
    )


# ----------------------------------------------------------------------
# Authentication & RBAC
# ----------------------------------------------------------------------
@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Authenticate and issue JWT access token",
)
def login_for_access_token(
    payload: Annotated[LoginRequest, Body()],
    request: Request,
    repo: Annotated[SentinelRepository, Depends(get_repository)],
) -> TokenResponse:
    user = repo.get_user_by_username(payload.username.strip())
    if (
        user is None
        or not user.is_active
        or not verify_password(payload.password, user.hashed_password)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    active_settings = _get_active_settings(request)
    token = create_access_token(
        username=user.username,
        role=user.role,
        settings=active_settings,
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        username=user.username,
        role=user.role,
    )


@router.post(
    "/auth/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user (Admin only when auth is enabled)",
)
def register_user(
    payload: Annotated[UserCreateRequest, Body()],
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _admin: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_ADMIN))],
) -> UserResponse:
    if repo.get_user_by_username(payload.username.strip()) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username {payload.username!r} already exists.",
        )
    if repo.get_user_by_email(payload.email.strip().lower()) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email {payload.email!r} is already registered.",
        )
    created = repo.create_user(
        username=payload.username,
        email=payload.email,
        hashed_password=hash_password(payload.password),
        role=payload.role,
    )
    return UserResponse(**created)


@router.get(
    "/auth/me",
    response_model=UserResponse,
    summary="Inspect current authenticated user",
)
def read_current_user(
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> UserResponse:
    return UserResponse(
        id=None,
        username=user.username,
        email=user.email,
        role=user.role,
        is_active=True,
    )


@router.get(
    "/auth/users",
    response_model=list[UserResponse],
    summary="List registered users (Admin only)",
)
def list_users(
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _admin: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_ADMIN))],
) -> list[UserResponse]:
    return [UserResponse(**u) for u in repo.list_users()]


# ----------------------------------------------------------------------
# Inference & Explainability
# ----------------------------------------------------------------------
@router.post(
    "/predict",
    response_model=PredictionResult,
    summary="Single machine failure prediction",
    description="Predict machine failure and determine risk level from a single sensor record.",
)
def predict_single(
    record: Annotated[SensorRecord, Body()],
    service: Annotated[InferenceService, Depends(get_inference_service)],
    tracker: Annotated[MonitoringTracker, Depends(get_monitoring_tracker)],
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    user: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_OPERATOR, ROLE_ADMIN))],
    machine_id: Annotated[str | None, Query(description="Optional machine identifier.")] = None,
    x_machine_id: Annotated[str | None, Header(alias="X-Machine-ID")] = None,
) -> PredictionResult:
    resolved_machine_id = machine_id or x_machine_id
    result = service.predict_single(record)

    # Record operational telemetry (non-blocking)
    tracker.record_model_usage(result.model_version)
    tracker.record_prediction(result.failure_probability, result.predicted_failure)
    tracker.record_sensor_telemetry(record.to_raw_dict())

    try:
        repo.save_prediction(
            record=record,
            result=result,
            machine_id=resolved_machine_id,
            source="api",
            created_by=user.username,
        )
    except Exception as exc:
        logger.warning("Failed to persist prediction history: %s", exc)

    return result


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Batch machine failure predictions",
    description="Generate predictions for a batch of sensor records under configurable batch limit.",
)
def predict_batch(
    payload: Annotated[BatchPredictionRequest | list[SensorRecord], Body()],
    service: Annotated[InferenceService, Depends(get_inference_service)],
    tracker: Annotated[MonitoringTracker, Depends(get_monitoring_tracker)],
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    user: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_OPERATOR, ROLE_ADMIN))],
    machine_id: Annotated[str | None, Query(description="Optional machine identifier.")] = None,
) -> BatchPredictionResponse:
    records = payload.records if isinstance(payload, BatchPredictionRequest) else payload
    results = service.predict_batch(records)

    # Record batch telemetry
    for r, rec in zip(results, records, strict=False):
        tracker.record_model_usage(r.model_version)
        tracker.record_prediction(r.failure_probability, r.predicted_failure)
        tracker.record_sensor_telemetry(rec.to_raw_dict())

    try:
        repo.save_predictions_batch(
            records=records,
            results=results,
            machine_id=machine_id,
            source="batch",
            created_by=user.username,
        )
    except Exception as exc:
        logger.warning("Failed to persist batch prediction history: %s", exc)

    return BatchPredictionResponse(
        count=len(results),
        model_version=service.metadata.model_version,
        predictions=results,
    )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Prediction attribution explanation",
    description="Compute SHAP feature contributions and narrative explanation for a sensor record.",
)
def explain_prediction(
    payload: Annotated[ExplainRequest, Body()],
    explainer: Annotated[ModelExplainer, Depends(get_model_explainer)],
    _user: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_OPERATOR, ROLE_ADMIN))],
) -> ExplainResponse:
    result = explainer.explain_record(
        payload.record.to_raw_dict(),
        prediction_id=payload.prediction_id,
        top_n=payload.top_n,
    )
    return ExplainResponse(
        prediction_id=result.prediction_id,
        model_name=result.model_name,
        model_version=result.model_version,
        predicted_probability=result.predicted_probability,
        base_value=result.base_value,
        contributions=result.contributions,
        top_risk_drivers=result.top_risk_drivers,
        top_risk_mitigators=result.top_risk_mitigators,
        summary_text=result.summary_text,
        causality_disclaimer=result.causality_disclaimer,
    )


# ----------------------------------------------------------------------
# Machines & Prediction History (PostgreSQL / SQLite)
# ----------------------------------------------------------------------
@router.get(
    "/machines",
    response_model=list[MachineResponse],
    summary="List registered industrial machines",
)
def list_machines(
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[MachineResponse]:
    rows = repo.list_machines(status=status_filter, limit=limit)
    return [MachineResponse(**row) for row in rows]


@router.post(
    "/machines",
    response_model=MachineResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create or update a machine record",
)
def upsert_machine(
    payload: Annotated[MachineUpsertRequest, Body()],
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _user: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_OPERATOR, ROLE_ADMIN))],
) -> MachineResponse:
    row = repo.upsert_machine(
        machine_id=payload.machine_id,
        name=payload.name,
        machine_type=payload.machine_type,
        location=payload.location,
        status=payload.status,
    )
    return MachineResponse(**row)


@router.get(
    "/machines/{machine_id}",
    response_model=MachineResponse,
    summary="Retrieve machine record by ID",
)
def get_machine(
    machine_id: str,
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
) -> MachineResponse:
    row = repo.get_machine(machine_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Machine {machine_id!r} not found.",
        )
    return MachineResponse(**row)


@router.delete(
    "/machines/{machine_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a machine record (Admin only)",
)
def delete_machine(
    machine_id: str,
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _admin: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_ADMIN))],
) -> None:
    if not repo.delete_machine(machine_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Machine {machine_id!r} not found.",
        )


@router.get(
    "/predictions/history",
    response_model=PredictionHistoryResponse,
    summary="Query persisted prediction history",
)
def get_prediction_history(
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
    machine_id: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    source: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> PredictionHistoryResponse:
    items = repo.list_predictions(
        machine_id=machine_id,
        risk_level=risk_level,
        source=source,
        limit=limit,
    )
    return PredictionHistoryResponse(count=len(items), items=items)


# ----------------------------------------------------------------------
# Monitoring, Automated Retraining & MQTT Ingestion
# ----------------------------------------------------------------------
@router.get(
    "/monitoring/summary",
    response_model=MonitoringSummaryResponse,
    summary="Monitoring and drift summary",
    description="Retrieve operational telemetry, recent latency percentiles, data drift status, and active alerts.",
)
def monitoring_summary(
    tracker: Annotated[MonitoringTracker, Depends(get_monitoring_tracker)],
    drift_detector: Annotated[DriftDetector, Depends(get_drift_detector)],
    alert_manager: Annotated[AlertManager, Depends(get_alert_manager)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
) -> MonitoringSummaryResponse:
    summary = tracker.get_summary()

    # Run drift check if sufficient sensor observations have been buffered
    sensor_df = tracker.get_buffered_sensor_frame()
    drift_report = None
    if len(sensor_df) >= 10:
        drift_report = drift_detector.evaluate_drift(
            sensor_df,
            current_failure_rate=summary.predictions.positive_rate,
        )

    # Evaluate alerts
    alert_manager.evaluate(tracker, drift_report)
    all_recent_alerts = alert_manager.get_recent_alerts()

    return MonitoringSummaryResponse(
        telemetry=summary.to_dict(),
        drift_report=drift_report.to_dict() if drift_report else None,
        active_alerts=[a.to_dict() for a in all_recent_alerts],
    )


@router.post(
    "/retrain",
    response_model=RetrainResponse,
    summary="Trigger automated model retraining (Admin only)",
)
def trigger_retraining(
    payload: Annotated[RetrainRequest, Body()],
    request: Request,
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _admin: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_ADMIN))],
) -> RetrainResponse:
    active_settings = _get_active_settings(request)
    retrainer = AutoRetrainer(settings=active_settings, repository=repo)
    outcome = retrainer.run_retraining(
        trigger_reason=payload.trigger_reason,
        force=payload.force,
        fast=payload.fast,
        on_promoted=reload_model_services,
    )
    return RetrainResponse(**outcome.to_dict())


@router.get(
    "/retrain/history",
    summary="List automated retraining audit runs",
)
def get_retraining_history(
    repo: Annotated[SentinelRepository, Depends(get_repository)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict[str, object]:
    runs = repo.list_retraining_runs(limit=limit)
    return {"count": len(runs), "items": runs}


@router.get(
    "/ingestion/mqtt/status",
    summary="Get real-time MQTT ingestion status and counters",
)
def get_mqtt_status(
    mqtt_service: Annotated[MqttIngestionService, Depends(get_mqtt_service)],
    _user: Annotated[
        AuthenticatedUser, Depends(require_roles(ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN))
    ],
) -> dict[str, object]:
    return mqtt_service.get_stats()


@router.post(
    "/ingestion/telemetry",
    summary="Ingest a telemetry event through the MQTT ingestion pipeline",
)
def ingest_telemetry_event(
    payload: Annotated[MqttTelemetryIngestRequest, Body()],
    mqtt_service: Annotated[MqttIngestionService, Depends(get_mqtt_service)],
    _user: Annotated[AuthenticatedUser, Depends(require_roles(ROLE_OPERATOR, ROLE_ADMIN))],
) -> dict[str, object]:
    try:
        return mqtt_service.process_message(payload.topic, payload.payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Telemetry ingestion failed: {exc}",
        ) from exc
