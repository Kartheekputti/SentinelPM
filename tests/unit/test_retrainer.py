"""Unit tests for automated model retraining and champion-challenger promotion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.config import Settings
from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.training.retrainer import AutoRetrainer


def _synthetic_training_frame(n_rows: int = 120) -> pd.DataFrame:
    """Create a balanced synthetic AI4I-compatible frame for fast retraining tests."""
    rows = []
    for i in range(n_rows):
        fail = 1 if i % 6 == 0 else 0
        rows.append(
            {
                "UDI": i + 1,
                "Product ID": f"M{14000 + i}",
                "Type": ["L", "M", "H"][i % 3],
                "Air temperature [K]": 303.0 if fail else 298.0 + (i % 3) * 0.2,
                "Process temperature [K]": 312.0 if fail else 308.5 + (i % 3) * 0.2,
                "Rotational speed [rpm]": 1250 if fail else 1600 + (i % 50),
                "Torque [Nm]": 68.0 if fail else 35.0 + (i % 10),
                "Tool wear [min]": 220 if fail else 40 + (i % 80),
                "Machine failure": fail,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        )
    return pd.DataFrame(rows)


def test_auto_retrainer_promotes_and_logs_run(tmp_path: Path) -> None:
    """Verify AutoRetrainer trains in staging, promotes artifacts, and logs to DB."""
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        database_url="sqlite:///:memory:",
        retrain_min_pr_auc=0.50,
    )
    db = DatabaseManager(settings=settings)
    db.init_db()
    repo = SentinelRepository(db)

    retrained_callback_called = False

    def _on_promoted() -> None:
        nonlocal retrained_callback_called
        retrained_callback_called = True

    retrainer = AutoRetrainer(settings=settings, repository=repo)
    outcome = retrainer.run_retraining(
        trigger_reason="drift",
        fast=True,
        frame=_synthetic_training_frame(),
        on_promoted=_on_promoted,
    )

    assert outcome.status == "promoted"
    assert outcome.promoted is True
    assert outcome.new_model is not None
    assert (settings.models_dir / "metadata.json").exists()
    assert retrained_callback_called is True

    runs = repo.list_retraining_runs()
    assert len(runs) == 1
    assert runs[0]["trigger_reason"] == "drift"
    assert runs[0]["promoted"] is True
    db.dispose()


def test_auto_retrainer_rejects_below_floor(tmp_path: Path) -> None:
    """Verify candidate model is rejected if CV score falls below retrain_min_pr_auc."""
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        database_url="sqlite:///:memory:",
        retrain_min_pr_auc=1.01,
    )
    db = DatabaseManager(settings=settings)
    db.init_db()
    repo = SentinelRepository(db)

    retrainer = AutoRetrainer(settings=settings, repository=repo)
    outcome = retrainer.run_retraining(
        trigger_reason="manual",
        fast=True,
        frame=_synthetic_training_frame(),
    )

    assert outcome.status == "rejected"
    assert outcome.promoted is False
    assert not (settings.models_dir / "metadata.json").exists()
    db.dispose()
