"""Unit tests for SentinelPM database persistence (machines, predictions, users, retraining)."""

from __future__ import annotations

from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.inference.schemas import PredictionResult, SensorRecord


def _sample_record() -> SensorRecord:
    return SensorRecord(
        **{
            "Air temperature [K]": 298.5,
            "Process temperature [K]": 308.9,
            "Rotational speed [rpm]": 1450.0,
            "Torque [Nm]": 45.0,
            "Tool wear [min]": 110.0,
            "Type": "M",
        }
    )


def _sample_result(risk_level: str = "high", prob: float = 0.85) -> PredictionResult:
    return PredictionResult(
        model_version="1.0.0",
        model_name="random_forest",
        predicted_failure=risk_level == "high",
        failure_probability=prob,
        risk_level=risk_level,
        threshold=0.31,
    )


def test_machine_crud_lifecycle() -> None:
    """Verify machine upsert, get, list, and delete operations."""
    db = DatabaseManager("sqlite:///:memory:")
    db.init_db()
    repo = SentinelRepository(db)

    created = repo.upsert_machine(
        machine_id="M14860",
        name="Spindle A",
        machine_type="L",
        location="Bay 1",
        status="operational",
    )
    assert created["machine_id"] == "M14860"
    assert created["name"] == "Spindle A"

    fetched = repo.get_machine("M14860")
    assert fetched is not None
    assert fetched["location"] == "Bay 1"

    updated = repo.upsert_machine(machine_id="M14860", status="maintenance")
    assert updated["status"] == "maintenance"

    machines = repo.list_machines()
    assert len(machines) == 1

    assert repo.delete_machine("M14860") is True
    assert repo.delete_machine("M14860") is False
    db.dispose()


def test_prediction_history_and_machine_auto_update() -> None:
    """Verify saving predictions persists history and updates associated machine state."""
    db = DatabaseManager("sqlite:///:memory:")
    db.init_db()
    repo = SentinelRepository(db)

    rec = _sample_record()
    res_high = _sample_result("high", 0.91)
    saved = repo.save_prediction(
        record=rec,
        result=res_high,
        machine_id="M20001",
        source="mqtt",
        created_by="mqtt-ingestor",
    )
    assert saved["machine_id"] == "M20001"
    assert saved["source"] == "mqtt"
    assert saved["risk_level"] == "high"

    machine = repo.get_machine("M20001")
    assert machine is not None
    assert machine["status"] == "warning"
    assert machine["last_risk_level"] == "high"
    assert machine["last_seen_at"] is not None

    # Save batch
    res_low_1 = _sample_result("low", 0.05)
    res_low_2 = _sample_result("low", 0.08)
    batch_count = repo.save_predictions_batch(
        records=[rec, rec],
        results=[res_low_1, res_low_2],
        machine_id="M20001",
        source="batch",
        created_by="operator",
    )
    assert batch_count == 2

    all_items = repo.list_predictions(machine_id="M20001")
    assert len(all_items) == 3

    mqtt_only = repo.list_predictions(source="mqtt")
    assert len(mqtt_only) == 1

    high_only = repo.list_predictions(risk_level="high")
    assert len(high_only) == 1
    db.dispose()


def test_retraining_run_audit_persistence() -> None:
    """Verify saving and listing automated retraining runs."""
    db = DatabaseManager("sqlite:///:memory:")
    db.init_db()
    repo = SentinelRepository(db)

    run = repo.save_retraining_run(
        run_id="retrain-abc123",
        trigger_reason="drift",
        status="promoted",
        previous_model="random_forest",
        new_model="xgboost",
        previous_cv_score=0.85,
        new_cv_score=0.89,
        promoted=True,
        details={"n_train": 8000},
    )
    assert run["promoted"] is True
    assert run["details"]["n_train"] == 8000

    runs = repo.list_retraining_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "retrain-abc123"
    db.dispose()
