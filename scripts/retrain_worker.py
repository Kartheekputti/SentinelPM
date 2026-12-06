"""Scheduled / drift-driven automated retraining worker for SentinelPM.

Usage:
    python -m scripts.retrain_worker [--once] [--force]
"""

from __future__ import annotations

import argparse
import time

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.db.repository import SentinelRepository
from app.db.session import DatabaseManager
from app.training.retrainer import AutoRetrainer

logger = get_logger(__name__)


def run_worker_cycle(*, force: bool = False) -> int:
    """Execute one retraining check/execution cycle."""
    settings = get_settings()
    db_manager = DatabaseManager(settings=settings)
    db_manager.init_db()
    repo = SentinelRepository(db_manager)

    retrainer = AutoRetrainer(settings=settings, repository=repo)
    outcome = retrainer.run_retraining(trigger_reason="scheduled", force=force, fast=True)
    logger.info("Retraining worker outcome: %s", outcome.to_dict())
    db_manager.dispose()
    return 0 if outcome.status != "failed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentinelPM automated retraining worker.")
    parser.add_argument(
        "--once", action="store_true", help="Run a single retraining cycle and exit."
    )
    parser.add_argument("--force", action="store_true", help="Force promotion if floor passes.")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level, force=True)

    if args.once:
        return run_worker_cycle(force=args.force)

    interval = max(60, int(settings.retrain_interval_seconds))
    logger.info("Starting SentinelPM retraining worker (interval=%ss)...", interval)
    while True:
        try:
            run_worker_cycle(force=args.force)
        except Exception as exc:
            logger.exception("Retraining cycle error: %s", exc)
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
