# SentinelPM — Empirical Performance Benchmarks

## 1. Test Environment

- **Operating System:** Windows 10 (64bit)
- **Processor:** Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
- **Python Version:** 3.11.9
- **Evaluated Model:** `random_forest`
- **Timestamp:** 2026-12-06T12:12:51.057727+00:00

## 2. Startup & Persistence Query Latency

- **Application Bootstrap Time:** `0.27 ms`
- **Model Loading & Warmup Time:** `30.93 ms`
- **Prediction History Query (100 rows):** `20.38 ms`

## 3. Single Prediction Latency

Evaluated over **50 consecutive inference requests** with feature engineering and DB persistence.

| Metric | Measured Value | Operational SLA Target | Status |
| --- | --- | --- | --- |
| Mean Latency | `66.06 ms` | < 100 ms | PASS |
| Median Latency (p50) | `64.1 ms` | < 100 ms | PASS |
| 95th Percentile (p95) | `81.5 ms` | <= 250.0 ms | PASS |
| 99th Percentile (p99) | `102.17 ms` | < 350 ms | PASS |
| Min / Max Latency | `59.72 ms` / `102.17 ms` | — | PASS |
| Error Rate | `0.00%` | 0.00% | PASS |

## 4. Batch Prediction Throughput

| Batch Size (records) | Elapsed Time (ms) | Throughput (records / sec) |
| --- | --- | --- |
| 10 | 70.31 ms | **142.2 rec/s** |
| 50 | 88.81 ms | **563.0 rec/s** |
| 100 | 115.66 ms | **864.6 rec/s** |
| 250 | 201.88 ms | **1238.3 rec/s** |
| 500 | 355.78 ms | **1405.4 rec/s** |
