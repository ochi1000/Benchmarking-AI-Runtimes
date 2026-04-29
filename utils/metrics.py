from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def compute_latency_stats(latency_ms: Iterable[float]) -> dict[str, float]:
    """Compute latency distribution and summary statistics in milliseconds."""
    latency = np.asarray(list(latency_ms), dtype=np.float64)
    if latency.size == 0:
        raise ValueError("Latency list is empty; cannot compute statistics.")

    return {
        "count": int(latency.size),
        "min_ms": float(np.min(latency)),
        "max_ms": float(np.max(latency)),
        "mean_ms": float(np.mean(latency)),
        "std_ms": float(np.std(latency)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p90_ms": float(np.percentile(latency, 90)),
        "p99_ms": float(np.percentile(latency, 99)),
    }


def calculate_throughput_fps(latency_ms: Iterable[float], batch_size: int = 1) -> float:
    """Compute throughput in frames-per-second from per-inference latencies."""
    latency = np.asarray(list(latency_ms), dtype=np.float64)
    total_time_s = float(np.sum(latency) / 1000.0)
    if total_time_s <= 0:
        return 0.0
    return float((latency.size * batch_size) / total_time_s)


def create_summary_dict(
    runtime: str,
    model_path: str,
    load_time_ms: float,
    latency_stats: dict[str, float],
    throughput_fps: float,
    memory_metrics_mb: dict[str, float | None],
    deployment_complexity: dict[str, Any],
    system_info: dict[str, Any],
) -> dict[str, Any]:
    """Build a consistent summary block for benchmark results."""
    return {
        "runtime": runtime,
        "model_path": model_path,
        "load_time_ms": load_time_ms,
        "latency_stats_ms": latency_stats,
        "throughput_fps": throughput_fps,
        "memory_metrics_mb": memory_metrics_mb,
        "deployment_complexity": deployment_complexity,
        "system_info": system_info,
    }


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_csv(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    flat_row = _flatten_dict(row)
    headers = sorted(flat_row.keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerow(flat_row)


def _flatten_dict(data: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            items.update(_flatten_dict(value, new_key, sep=sep))
        else:
            items[new_key] = value
    return items
