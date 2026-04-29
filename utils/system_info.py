from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any

import psutil


def collect_system_info(
    runtime_name: str,
    runtime_provider: str | None = None,
    device_label: str | None = None,
) -> dict[str, Any]:
    """Collect lightweight host metadata for benchmark records."""
    vm = psutil.virtual_memory()
    system_info: dict[str, Any] = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
        },
        "cpu": {
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "max_frequency_mhz": _safe_cpu_freq_max(),
        },
        "memory": {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
        },
        "runtime": {
            "name": runtime_name,
            "provider_or_device": runtime_provider,
        },
        "device_label": device_label,
        "gpu": _collect_gpu_info(),
    }
    return system_info


def _safe_cpu_freq_max() -> float | None:
    try:
        freq = psutil.cpu_freq()
        if freq is None:
            return None
        return round(float(freq.max), 2)
    except Exception:
        return None


def _collect_gpu_info() -> dict[str, Any] | None:
    # Keep this robust: if nvidia-smi is unavailable, return None.
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=2)
    except Exception:
        return None

    first_line = next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)
    if not first_line:
        return None

    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return {"raw": first_line}
    return {
        "name": parts[0],
        "memory_total_mb": _safe_int(parts[1]),
        "driver_version": parts[2],
    }


def _safe_int(value: str) -> int | None:
    try:
        return int(value)
    except Exception:
        return None

