from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import openvino as ov
except Exception as exc:  # pragma: no cover - depends on environment
    ov = None
    _OV_IMPORT_ERROR = exc
else:
    _OV_IMPORT_ERROR = None


class OpenVINORunner:
    """OpenVINO runner for Intel CPU benchmarking."""

    def __init__(self, model_path: str | Path, device: str = "CPU") -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.core: Any | None = None
        self.compiled_model: Any | None = None
        self.infer_request: Any | None = None
        self.input_name: str | None = None

    def load_model(self) -> float:
        """Load OpenVINO model and return initialization time in milliseconds."""
        if ov is None:
            raise RuntimeError("openvino is not available. Install `openvino`.") from _OV_IMPORT_ERROR

        model_xml = _resolve_openvino_model_xml(self.model_path)

        start = time.perf_counter()
        self.core = ov.Core()
        model = self.core.read_model(model=str(model_xml))
        self.compiled_model = self.core.compile_model(model=model, device_name=self.device)
        self.infer_request = self.compiled_model.create_infer_request()

        input_port = self.compiled_model.inputs[0]
        try:
            self.input_name = input_port.get_any_name()
        except Exception:
            # Some versions do not expose an explicit name; in that case OpenVINO
            # accepts the input port object as dictionary key.
            self.input_name = None

        return (time.perf_counter() - start) * 1000.0

    def warmup(self, input_tensor: np.ndarray, runs: int = 5) -> None:
        for _ in range(max(0, runs)):
            self.infer(input_tensor)

    def infer(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        if self.infer_request is None or self.compiled_model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        feed = np.ascontiguousarray(input_tensor, dtype=np.float32)
        if self.input_name is None:
            key = self.compiled_model.inputs[0]
        else:
            key = self.input_name

        start = time.perf_counter()
        raw_outputs = self.infer_request.infer({key: feed})
        latency_ms = (time.perf_counter() - start) * 1000.0

        outputs = [np.asarray(v) for v in raw_outputs.values()]
        return outputs, latency_ms

    def get_runtime_name(self) -> str:
        return "OpenVINO"

    def get_runtime_provider(self) -> str:
        return self.device


def _resolve_openvino_model_xml(model_path: Path) -> Path:
    if model_path.is_file():
        if model_path.suffix.lower() != ".xml":
            raise ValueError(f"Expected OpenVINO .xml model file, got: {model_path}")
        return model_path

    if model_path.is_dir():
        xml_files = sorted(model_path.glob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No .xml file found inside directory: {model_path}")
        return xml_files[0]

    raise FileNotFoundError(f"OpenVINO model path not found: {model_path}")

