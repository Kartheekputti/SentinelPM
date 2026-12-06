"""Automated API performance benchmark SLA test."""

from __future__ import annotations

import pytest

from scripts.benchmark import run_benchmarks


@pytest.mark.integration
def test_api_performance_meets_sla() -> None:
    """Verify single prediction p95 latency <= 250ms and 0% error rate."""
    report = run_benchmarks(num_single=15, max_p95_ms=250.0, fail_on_sla=True)
    assert report["sla_passed"] is True
    single = report["single_prediction"]
    assert isinstance(single, dict)
    assert single["error_rate"] == 0.0
    assert single["p95_ms"] <= 250.0
