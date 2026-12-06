"""Data access repository for machines, prediction history, users, and retraining runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import (
    MachineRecord,
    PredictionHistoryRecord,
    RetrainingRunRecord,
    UserRecord,
)
from app.db.session import DatabaseManager
from app.inference.schemas import PredictionResult, SensorRecord


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.isoformat()


class SentinelRepository:
    """Repository encapsulating CRUD and query operations for SentinelPM."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def get_user_by_username(self, username: str) -> UserRecord | None:
        with self.db.session_scope() as session:
            return session.scalar(select(UserRecord).where(UserRecord.username == username))

    def get_user_by_email(self, email: str) -> UserRecord | None:
        with self.db.session_scope() as session:
            return session.scalar(select(UserRecord).where(UserRecord.email == email))

    def create_user(
        self,
        *,
        username: str,
        email: str,
        hashed_password: str,
        role: str = "viewer",
        is_active: bool = True,
    ) -> dict[str, Any]:
        with self.db.session_scope() as session:
            user = UserRecord(
                username=username.strip(),
                email=email.strip().lower(),
                hashed_password=hashed_password,
                role=role,
                is_active=is_active,
            )
            session.add(user)
            session.flush()
            return self._user_to_dict(user)

    def list_users(self) -> list[dict[str, Any]]:
        with self.db.session_scope() as session:
            rows = session.scalars(select(UserRecord).order_by(UserRecord.id)).all()
            return [self._user_to_dict(u) for u in rows]

    @staticmethod
    def _user_to_dict(user: UserRecord) -> dict[str, Any]:
        return {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
            "created_at": _iso(user.created_at),
        }

    # ------------------------------------------------------------------
    # Machines
    # ------------------------------------------------------------------
    def upsert_machine(
        self,
        *,
        machine_id: str,
        name: str | None = None,
        machine_type: str = "M",
        location: str = "Factory Floor A",
        status: str = "operational",
        last_risk_level: str | None = None,
        last_seen_at: datetime | None = None,
    ) -> dict[str, Any]:
        with self.db.session_scope() as session:
            existing = session.scalar(
                select(MachineRecord).where(MachineRecord.machine_id == machine_id)
            )
            if existing is None:
                existing = MachineRecord(
                    machine_id=machine_id,
                    name=name or f"Machine {machine_id}",
                    machine_type=machine_type.upper(),
                    location=location,
                    status=status,
                    last_risk_level=last_risk_level,
                    last_seen_at=last_seen_at,
                )
                session.add(existing)
            else:
                if name is not None:
                    existing.name = name
                if machine_type:
                    existing.machine_type = machine_type.upper()
                if location:
                    existing.location = location
                if status:
                    existing.status = status
                if last_risk_level is not None:
                    existing.last_risk_level = last_risk_level
                if last_seen_at is not None:
                    existing.last_seen_at = last_seen_at
            session.flush()
            return self._machine_to_dict(existing)

    def get_machine(self, machine_id: str) -> dict[str, Any] | None:
        with self.db.session_scope() as session:
            row = session.scalar(
                select(MachineRecord).where(MachineRecord.machine_id == machine_id)
            )
            return self._machine_to_dict(row) if row is not None else None

    def list_machines(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(MachineRecord).order_by(MachineRecord.machine_id).limit(limit)
            if status:
                stmt = stmt.where(MachineRecord.status == status)
            rows = session.scalars(stmt).all()
            return [self._machine_to_dict(r) for r in rows]

    def delete_machine(self, machine_id: str) -> bool:
        with self.db.session_scope() as session:
            row = session.scalar(
                select(MachineRecord).where(MachineRecord.machine_id == machine_id)
            )
            if row is None:
                return False
            session.delete(row)
            return True

    @staticmethod
    def _machine_to_dict(machine: MachineRecord) -> dict[str, Any]:
        return {
            "id": machine.id,
            "machine_id": machine.machine_id,
            "name": machine.name,
            "machine_type": machine.machine_type,
            "location": machine.location,
            "status": machine.status,
            "last_risk_level": machine.last_risk_level,
            "last_seen_at": _iso(machine.last_seen_at),
            "created_at": _iso(machine.created_at),
        }

    # ------------------------------------------------------------------
    # Prediction History
    # ------------------------------------------------------------------
    def save_prediction(
        self,
        *,
        record: SensorRecord,
        result: PredictionResult,
        machine_id: str | None = None,
        source: str = "api",
        created_by: str | None = None,
    ) -> dict[str, Any]:
        with self.db.session_scope() as session:
            row = self._build_prediction_row(
                session=session,
                record=record,
                result=result,
                machine_id=machine_id,
                source=source,
                created_by=created_by,
            )
            session.flush()
            return self._prediction_to_dict(row)

    def save_predictions_batch(
        self,
        *,
        records: list[SensorRecord],
        results: list[PredictionResult],
        machine_id: str | None = None,
        source: str = "batch",
        created_by: str | None = None,
    ) -> int:
        with self.db.session_scope() as session:
            count = 0
            for rec, res in zip(records, results, strict=False):
                self._build_prediction_row(
                    session=session,
                    record=rec,
                    result=res,
                    machine_id=machine_id,
                    source=source,
                    created_by=created_by,
                )
                count += 1
            return count

    def _build_prediction_row(
        self,
        *,
        session: Session,
        record: SensorRecord,
        result: PredictionResult,
        machine_id: str | None,
        source: str,
        created_by: str | None,
    ) -> PredictionHistoryRecord:
        now = datetime.now(UTC)
        if machine_id:
            machine = session.scalar(
                select(MachineRecord).where(MachineRecord.machine_id == machine_id)
            )
            new_status = "warning" if result.risk_level == "high" else "operational"
            if machine is None:
                session.add(
                    MachineRecord(
                        machine_id=machine_id,
                        name=f"Machine {machine_id}",
                        machine_type=record.type,
                        status=new_status,
                        last_risk_level=result.risk_level,
                        last_seen_at=now,
                    )
                )
            else:
                machine.status = new_status
                machine.last_risk_level = result.risk_level
                machine.last_seen_at = now

        row = PredictionHistoryRecord(
            prediction_id=result.prediction_id,
            machine_id=machine_id,
            model_name=result.model_name,
            model_version=result.model_version,
            predicted_failure=result.predicted_failure,
            failure_probability=float(result.failure_probability),
            risk_level=result.risk_level,
            threshold=float(result.threshold),
            source=source,
            machine_type=record.type,
            air_temperature_k=float(record.air_temperature_k),
            process_temperature_k=float(record.process_temperature_k),
            rotational_speed_rpm=float(record.rotational_speed_rpm),
            torque_nm=float(record.torque_nm),
            tool_wear_min=float(record.tool_wear_min),
            created_by=created_by,
            created_at=now,
        )
        session.add(row)
        return row

    def list_predictions(
        self,
        *,
        machine_id: str | None = None,
        risk_level: str | None = None,
        source: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(PredictionHistoryRecord).order_by(
                desc(PredictionHistoryRecord.created_at), desc(PredictionHistoryRecord.id)
            )
            if machine_id:
                stmt = stmt.where(PredictionHistoryRecord.machine_id == machine_id)
            if risk_level:
                stmt = stmt.where(PredictionHistoryRecord.risk_level == risk_level.lower())
            if source:
                stmt = stmt.where(PredictionHistoryRecord.source == source.lower())
            rows = session.scalars(stmt.limit(limit)).all()
            return [self._prediction_to_dict(r) for r in rows]

    @staticmethod
    def _prediction_to_dict(row: PredictionHistoryRecord) -> dict[str, Any]:
        return {
            "id": row.id,
            "prediction_id": row.prediction_id,
            "machine_id": row.machine_id,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "predicted_failure": row.predicted_failure,
            "failure_probability": round(row.failure_probability, 6),
            "risk_level": row.risk_level,
            "threshold": row.threshold,
            "source": row.source,
            "machine_type": row.machine_type,
            "air_temperature_k": row.air_temperature_k,
            "process_temperature_k": row.process_temperature_k,
            "rotational_speed_rpm": row.rotational_speed_rpm,
            "torque_nm": row.torque_nm,
            "tool_wear_min": row.tool_wear_min,
            "created_by": row.created_by,
            "created_at": _iso(row.created_at),
        }

    # ------------------------------------------------------------------
    # Retraining Runs
    # ------------------------------------------------------------------
    def save_retraining_run(
        self,
        *,
        run_id: str,
        trigger_reason: str,
        status: str,
        previous_model: str | None = None,
        new_model: str | None = None,
        previous_cv_score: float | None = None,
        new_cv_score: float | None = None,
        promoted: bool = False,
        details: dict[str, Any] | None = None,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
    ) -> dict[str, Any]:
        with self.db.session_scope() as session:
            row = RetrainingRunRecord(
                run_id=run_id,
                trigger_reason=trigger_reason,
                status=status,
                previous_model=previous_model,
                new_model=new_model,
                previous_cv_score=previous_cv_score,
                new_cv_score=new_cv_score,
                promoted=promoted,
                details_json=json.dumps(details or {}),
                started_at=started_at or datetime.now(UTC),
                completed_at=completed_at or datetime.now(UTC),
            )
            session.add(row)
            session.flush()
            return self._retraining_to_dict(row)

    def list_retraining_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session_scope() as session:
            rows = session.scalars(
                select(RetrainingRunRecord)
                .order_by(desc(RetrainingRunRecord.started_at), desc(RetrainingRunRecord.id))
                .limit(limit)
            ).all()
            return [self._retraining_to_dict(r) for r in rows]

    @staticmethod
    def _retraining_to_dict(row: RetrainingRunRecord) -> dict[str, Any]:
        return {
            "id": row.id,
            "run_id": row.run_id,
            "trigger_reason": row.trigger_reason,
            "status": row.status,
            "previous_model": row.previous_model,
            "new_model": row.new_model,
            "previous_cv_score": row.previous_cv_score,
            "new_cv_score": row.new_cv_score,
            "promoted": row.promoted,
            "details": json.loads(row.details_json or "{}"),
            "started_at": _iso(row.started_at),
            "completed_at": _iso(row.completed_at),
        }
