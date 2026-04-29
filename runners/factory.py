from __future__ import annotations

from pathlib import Path
from typing import Any

RUNTIME_ALIASES = {
    "ort": "ort",
    "onnxruntime": "ort",
    "onnx": "ort",
    "trt": "trt",
    "tensorrt": "trt",
    "ov": "ov",
    "openvino": "ov",
    "litert": "litert",
    "tflite": "litert",
}


def normalize_runtime_name(runtime: str) -> str:
    key = runtime.strip().lower()
    if key not in RUNTIME_ALIASES:
        raise ValueError(f"Unsupported runtime '{runtime}'. Supported: {sorted(set(RUNTIME_ALIASES))}")
    return RUNTIME_ALIASES[key]


def create_runner(runtime: str, model_path: str | Path, **kwargs: Any) -> Any:
    runtime_key = normalize_runtime_name(runtime)
    model_path = Path(model_path)

    if runtime_key == "ort":
        from runners.ort_runner import ONNXRuntimeRunner

        return ONNXRuntimeRunner(model_path=model_path, providers=kwargs.get("providers"))
    if runtime_key == "trt":
        from runners.trt_runner import TensorRTRunner

        return TensorRTRunner(model_path=model_path)
    if runtime_key == "ov":
        from runners.ov_runner import OpenVINORunner

        return OpenVINORunner(model_path=model_path, device=kwargs.get("ov_device", "CPU"))
    if runtime_key == "litert":
        from runners.litert_runner import LiteRTRunner

        return LiteRTRunner(model_path=model_path, num_threads=kwargs.get("num_threads"))

    raise ValueError(f"Unsupported runtime: {runtime}")
