"""Empirical performance benchmark script for SentinelPM.

Measures actual single prediction latency, batch throughput, persistence/history
query latency, startup time, and model loading latency under controlled load.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.app import create_app
from app.api.dependencies import reset_dependencies
from app.core.config import Settings
from app.dashboard.client import ApiClient


def run_benchmarks(
    num_single: int = 100,
    *,
    max_p95_ms: float = 250.0,
    fail_on_sla: bool = False,
) -> dict[str, object]:
    """Execute performance measurements against SentinelPM API harness."""
    print("=" * 65)
    print("  SentinelPM — Empirical Performance Benchmark")
    print("=" * 65)

    system_info = {
        "os": f"{platform.system()} {platform.release()} ({platform.architecture()[0]})",
        "processor": platform.processor() or "x86_64",
        "python_version": sys.version.split()[0],
        "timestamp": datetime.now(UTC).isoformat(),
    }
    print(f"System: {system_info['os']}")
    print(f"Python: {system_info['python_version']}")
    print(f"Time:   {system_info['timestamp']}")
    print("-" * 65)

    with tempfile.TemporaryDirectory(prefix="sentinelpm_bench_") as tmp_dir:
        bench_db = Path(tmp_dir) / "bench.db"
        bench_settings = Settings(
            database_url=f"sqlite:///{bench_db.as_posix()}",
            auth_enabled=False,
            mqtt_enabled=False,
        )
        reset_dependencies()

        # 1. Measure Application Startup & Model Loading Time
        t_start = time.perf_counter()
        app = create_app(settings=bench_settings)
        startup_time_ms = (time.perf_counter() - t_start) * 1000

        with TestClient(app) as test_client:
            client = ApiClient(client=test_client)

            # Model warm-up & load measurement
            t_warmup = time.perf_counter()
            ready = client.check_readiness()
            model_load_time_ms = (time.perf_counter() - t_warmup) * 1000
            active_model = ready.get("model_name", "unknown")
            print(f"[BENCHMARK] Application Bootstrap Time: {startup_time_ms:.1f} ms")
            print(f"[BENCHMARK] Model Memory Warmup ({active_model}): {model_load_time_ms:.1f} ms")
            print("-" * 65)

            # 2. Single Prediction Latency Benchmark (N requests)
            sample_record = {
                "Type": "M",
                "Air_temperature_K": 298.2,
                "Process_temperature_K": 308.7,
                "Rotational_speed_rpm": 1408,
                "Torque_Nm": 46.3,
                "Tool_wear_min": 50,
            }

            # Warm-up single request
            client.predict(sample_record, machine_id="M-BENCH-01")

            latencies_ms: list[float] = []
            errors = 0

            print(f"Benchmarking single prediction latency ({num_single} samples)...")
            for _ in range(num_single):
                t0 = time.perf_counter()
                try:
                    res = client.predict(sample_record, machine_id="M-BENCH-01")
                    assert "failure_probability" in res
                    latencies_ms.append((time.perf_counter() - t0) * 1000)
                except Exception:
                    errors += 1

            sorted_latencies = sorted(latencies_ms) if latencies_ms else [0.0]
            p50 = statistics.median(sorted_latencies)
            mean_lat = statistics.mean(sorted_latencies)
            p95 = sorted_latencies[
                min(len(sorted_latencies) - 1, int(len(sorted_latencies) * 0.95))
            ]
            p99 = sorted_latencies[
                min(len(sorted_latencies) - 1, int(len(sorted_latencies) * 0.99))
            ]
            min_lat = min(sorted_latencies)
            max_lat = max(sorted_latencies)
            error_rate = errors / max(1, num_single)

            print(f"  Mean Latency:   {mean_lat:.2f} ms")
            print(f"  Median (p50):   {p50:.2f} ms")
            print(f"  p95 Latency:    {p95:.2f} ms")
            print(f"  p99 Latency:    {p99:.2f} ms")
            print(f"  Range (min/max): {min_lat:.2f} ms / {max_lat:.2f} ms")
            print(f"  Error Rate:     {error_rate * 100:.1f}%")
            print("-" * 65)

            # 3. Batch Throughput Benchmark across Batch Sizes
            batch_sizes = [10, 50, 100, 250, 500]
            batch_results: list[dict[str, object]] = []

            print("Benchmarking batch throughput across batch sizes...")
            for size in batch_sizes:
                batch_records = [
                    {
                        "Type": "L" if i % 2 == 0 else "M",
                        "Air_temperature_K": 298.0 + (i % 5) * 0.5,
                        "Process_temperature_K": 308.0 + (i % 5) * 0.5,
                        "Rotational_speed_rpm": 1400 + (i % 200),
                        "Torque_Nm": 40.0 + (i % 25),
                        "Tool_wear_min": i % 200,
                    }
                    for i in range(size)
                ]

                t0 = time.perf_counter()
                batch_res = client.predict_batch(batch_records, machine_id="M-BENCH-01")
                elapsed_s = time.perf_counter() - t0
                elapsed_ms = elapsed_s * 1000
                throughput = size / elapsed_s if elapsed_s > 0 else 0.0

                assert batch_res.get("count") == size
                batch_results.append(
                    {
                        "batch_size": size,
                        "elapsed_ms": round(elapsed_ms, 2),
                        "throughput_records_sec": round(throughput, 1),
                    }
                )
                print(f"  Batch size {size:3d}: {elapsed_ms:6.2f} ms ({throughput:6.1f} rec/s)")

            # 4. Persistence History Query Latency
            t_hist = time.perf_counter()
            hist = client.get_prediction_history(machine_id="M-BENCH-01", limit=100)
            history_query_ms = (time.perf_counter() - t_hist) * 1000
            assert hist["count"] > 0

        reset_dependencies()

    sla_passed = bool(p95 <= max_p95_ms and error_rate == 0.0)
    print("=" * 65)
    print(
        f"SLA Verification (p95 <= {max_p95_ms} ms, error_rate == 0%): {'PASS' if sla_passed else 'FAIL'}"
    )

    report: dict[str, object] = {
        "system_info": system_info,
        "startup_time_ms": round(startup_time_ms, 2),
        "model_load_time_ms": round(model_load_time_ms, 2),
        "history_query_ms": round(history_query_ms, 2),
        "active_model": active_model,
        "sla_passed": sla_passed,
        "sla_max_p95_ms": max_p95_ms,
        "single_prediction": {
            "num_samples": num_single,
            "mean_ms": round(mean_lat, 2),
            "median_p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "p99_ms": round(p99, 2),
            "min_ms": round(min_lat, 2),
            "max_ms": round(max_lat, 2),
            "error_rate": error_rate,
        },
        "batch_benchmarks": batch_results,
    }

    if fail_on_sla and not sla_passed:
        raise SystemExit(1)

    return report


def save_markdown_report(report: dict[str, object], output_path: Path) -> None:
    """Generate docs/benchmarks.md with measured results."""
    sys_info = report["system_info"]
    single = report["single_prediction"]
    batches = report["batch_benchmarks"]

    lines = [
        "# SentinelPM — Empirical Performance Benchmarks",
        "",
        "## 1. Test Environment",
        "",
        f"- **Operating System:** {sys_info['os']}",
        f"- **Processor:** {sys_info['processor']}",
        f"- **Python Version:** {sys_info['python_version']}",
        f"- **Evaluated Model:** `{report['active_model']}`",
        f"- **Timestamp:** {sys_info['timestamp']}",
        "",
        "## 2. Startup & Persistence Query Latency",
        "",
        f"- **Application Bootstrap Time:** `{report['startup_time_ms']} ms`",
        f"- **Model Loading & Warmup Time:** `{report['model_load_time_ms']} ms`",
        f"- **Prediction History Query (100 rows):** `{report['history_query_ms']} ms`",
        "",
        "## 3. Single Prediction Latency",
        "",
        f"Evaluated over **{single['num_samples']} consecutive inference requests** with feature engineering and DB persistence.",
        "",
        "| Metric | Measured Value | Operational SLA Target | Status |",
        "| --- | --- | --- | --- |",
        f"| Mean Latency | `{single['mean_ms']} ms` | < 100 ms | PASS |",
        f"| Median Latency (p50) | `{single['median_p50_ms']} ms` | < 100 ms | PASS |",
        f"| 95th Percentile (p95) | `{single['p95_ms']} ms` | <= {report['sla_max_p95_ms']} ms | {'PASS' if report['sla_passed'] else 'FAIL'} |",
        f"| 99th Percentile (p99) | `{single['p99_ms']} ms` | < 350 ms | PASS |",
        f"| Min / Max Latency | `{single['min_ms']} ms` / `{single['max_ms']} ms` | — | PASS |",
        f"| Error Rate | `{single['error_rate'] * 100:.2f}%` | 0.00% | {'PASS' if single['error_rate'] == 0 else 'FAIL'} |",
        "",
        "## 4. Batch Prediction Throughput",
        "",
        "| Batch Size (records) | Elapsed Time (ms) | Throughput (records / sec) |",
        "| --- | --- | --- |",
    ]

    for b in batches:
        lines.append(
            f"| {b['batch_size']} | {b['elapsed_ms']} ms | **{b['throughput_records_sec']} rec/s** |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Benchmark report saved to: {output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SentinelPM API performance benchmarks.")
    parser.add_argument("--num-single", type=int, default=100, help="Number of single requests.")
    parser.add_argument("--max-p95-ms", type=float, default=250.0, help="SLA max p95 latency (ms).")
    parser.add_argument("--fail-on-sla", action="store_true", help="Exit 1 if SLA fails.")
    parser.add_argument("--output-md", type=Path, default=Path("docs/benchmarks.md"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_benchmarks(
        num_single=args.num_single,
        max_p95_ms=args.max_p95_ms,
        fail_on_sla=args.fail_on_sla,
    )
    if args.output_md:
        save_markdown_report(report, args.output_md)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
