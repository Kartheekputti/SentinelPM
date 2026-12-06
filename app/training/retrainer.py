"""Automated model retraining and champion-challenger promotion pipeline."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.data.loader import load_raw_dataset
from app.db.repository import SentinelRepository
from app.registry.manager import ModelRegistryManager
from app.training.config import ModelSpec, TrainingConfig, default_training_config
from app.training.trainer import run_training

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrainingOutcome:
    """Result returned by an automated retraining execution."""

    run_id: str
    trigger_reason: str
    status: str
    previous_model: str | None
    new_model: str | None
    previous_cv_score: float | None
    new_cv_score: float | None
    promoted: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "trigger_reason": self.trigger_reason,
            "status": self.status,
            "previous_model": self.previous_model,
            "new_model": self.new_model,
            "previous_cv_score": self.previous_cv_score,
            "new_cv_score": self.new_cv_score,
            "promoted": self.promoted,
            "message": self.message,
        }


def build_fast_retraining_config(random_seed: int = 42) -> TrainingConfig:
    """Return a compact, fast TrainingConfig suitable for automated retraining."""
    return TrainingConfig(
        random_seed=random_seed,
        test_size=0.2,
        cv_folds=3,
        search="grid",
        n_jobs=1,
        models=(
            ModelSpec(name="dummy", enabled=True, scale=False, params={}),
            ModelSpec(
                name="logistic_regression",
                enabled=True,
                scale=True,
                params={"model__C": [1.0]},
            ),
            ModelSpec(
                name="random_forest",
                enabled=True,
                scale=False,
                params={
                    "model__n_estimators": [80],
                    "model__max_depth": [12],
                    "model__min_samples_leaf": [1],
                },
            ),
            ModelSpec(
                name="xgboost",
                enabled=True,
                scale=False,
                params={
                    "model__n_estimators": [80],
                    "model__max_depth": [4],
                    "model__learning_rate": [0.1],
                },
            ),
        ),
    )


class AutoRetrainer:
    """Evaluates drift triggers, retrains candidate models, and gates promotion."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        repository: SentinelRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository

    def _get_current_champion(self) -> tuple[str | None, float | None]:
        try:
            registry = ModelRegistryManager(settings=self.settings)
            meta = registry.get_model_metadata()
            return meta.model_name, meta.cv_score
        except Exception:
            return None, None

    def run_retraining(
        self,
        *,
        trigger_reason: str = "manual",
        force: bool = False,
        fast: bool = True,
        dataset_path: Path | None = None,
        frame: pd.DataFrame | None = None,
        on_promoted: Callable[[], None] | None = None,
    ) -> RetrainingOutcome:
        """Execute training in an isolated staging folder and promote if quality passes."""
        run_id = f"retrain-{uuid.uuid4().hex[:12]}"
        started_at = datetime.now(UTC)
        prev_model, prev_cv = self._get_current_champion()

        try:
            training_frame = (
                frame.copy()
                if frame is not None
                else load_raw_dataset(dataset_path, settings=self.settings)
            )
            config = (
                build_fast_retraining_config(self.settings.random_seed)
                if fast
                else default_training_config()
            )

            with tempfile.TemporaryDirectory(prefix="sentinelpm_retrain_") as tmp_dir:
                staging_artifacts = Path(tmp_dir) / "artifacts"
                staging_settings = self.settings.model_copy(
                    update={"artifacts_dir": staging_artifacts}
                )
                report = run_training(training_frame, config, settings=staging_settings)

                best_result = next(
                    (r for r in report.results if r.name == report.best_model),
                    None,
                )
                new_model = report.best_model
                new_cv = float(best_result.cv_score) if best_result else 0.0

                meets_floor = new_cv >= self.settings.retrain_min_pr_auc
                improves_or_matches = prev_cv is None or new_cv >= (float(prev_cv) - 0.01) or force
                promoted = bool(meets_floor and improves_or_matches)

                if promoted:
                    self._promote_staged_artifacts(staging_artifacts)
                    status_str = "promoted"
                    message = (
                        f"Promoted {new_model} (CV PR-AUC={new_cv:.4f}) "
                        f"over {prev_model or 'none'}."
                    )
                    if on_promoted is not None:
                        on_promoted()
                else:
                    status_str = "rejected"
                    message = (
                        f"Rejected candidate {new_model} (CV PR-AUC={new_cv:.4f}); "
                        f"kept {prev_model or 'existing'} (CV PR-AUC={prev_cv})."
                    )

                details = {
                    "n_train": report.n_train,
                    "n_test": report.n_test,
                    "fast_mode": fast,
                    "force": force,
                    "leaderboard": report.leaderboard(),
                }

        except Exception as exc:
            logger.exception("Automated retraining run %s failed: %s", run_id, exc)
            completed_at = datetime.now(UTC)
            if self.repository is not None:
                self.repository.save_retraining_run(
                    run_id=run_id,
                    trigger_reason=trigger_reason,
                    status="failed",
                    previous_model=prev_model,
                    previous_cv_score=prev_cv,
                    promoted=False,
                    details={"error": str(exc)},
                    started_at=started_at,
                    completed_at=completed_at,
                )
            return RetrainingOutcome(
                run_id=run_id,
                trigger_reason=trigger_reason,
                status="failed",
                previous_model=prev_model,
                new_model=None,
                previous_cv_score=prev_cv,
                new_cv_score=None,
                promoted=False,
                message=f"Retraining failed: {exc}",
            )

        completed_at = datetime.now(UTC)
        if self.repository is not None:
            self.repository.save_retraining_run(
                run_id=run_id,
                trigger_reason=trigger_reason,
                status=status_str,
                previous_model=prev_model,
                new_model=new_model,
                previous_cv_score=prev_cv,
                new_cv_score=round(new_cv, 4),
                promoted=promoted,
                details=details,
                started_at=started_at,
                completed_at=completed_at,
            )

        return RetrainingOutcome(
            run_id=run_id,
            trigger_reason=trigger_reason,
            status=status_str,
            previous_model=prev_model,
            new_model=new_model,
            previous_cv_score=prev_cv,
            new_cv_score=round(new_cv, 4),
            promoted=promoted,
            message=message,
        )

    def _promote_staged_artifacts(self, staging_artifacts: Path) -> None:
        """Copy validated staging models and reports into active artifacts_dir."""
        staged_models = staging_artifacts / "models"
        staged_reports = staging_artifacts / "reports"
        self.settings.models_dir.mkdir(parents=True, exist_ok=True)
        self.settings.reports_dir.mkdir(parents=True, exist_ok=True)

        if staged_models.exists():
            for item in staged_models.iterdir():
                if item.is_file():
                    shutil.copy2(item, self.settings.models_dir / item.name)
        if staged_reports.exists():
            for item in staged_reports.iterdir():
                if item.is_file():
                    shutil.copy2(item, self.settings.reports_dir / item.name)
