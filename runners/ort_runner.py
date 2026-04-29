from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import onnxruntime as ort
except Exception as exc:  # pragma: no cover - depends on environment
    ort = None
    _ORT_IMPORT_ERROR = exc
else:
    _ORT_IMPORT_ERROR = None


class ONNXRuntimeRunner:
    """ONNX Runtime runner supporting CPU by default and CUDA when requested."""

    def __init__(self, model_path: str | Path, providers: list[str] | None = None) -> None:
        self.model_path = Path(model_path)
        self.providers = providers or ["CPUExecutionProvider"]
        self.session: Any | None = None
        self.input_name: str | None = None
        self.output_names: list[str] | None = None
        self._active_providers: list[str] = list(self.providers)

    def load_model(self) -> float:
        """Load ONNX model and return initialization time in milliseconds."""
        if ort is None:
            raise RuntimeError(
                "onnxruntime is not available. Install `onnxruntime` or `onnxruntime-gpu`."
            ) from _ORT_IMPORT_ERROR
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        start = time.perf_counter()
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self._active_providers = self.session.get_providers()
        return (time.perf_counter() - start) * 1000.0

    def warmup(self, input_tensor: np.ndarray, runs: int = 5) -> None:
        for _ in range(max(0, runs)):
            self.infer(input_tensor)

    def infer(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        """Run one inference and return outputs + latency in milliseconds."""
        if self.session is None or self.input_name is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        feed = np.ascontiguousarray(input_tensor, dtype=np.float32)

        start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: feed})
        latency_ms = (time.perf_counter() - start) * 1000.0
        return outputs, latency_ms

    def get_runtime_name(self) -> str:
        return "ONNX Runtime"

    def get_runtime_provider(self) -> str:
        return ",".join(self._active_providers)

