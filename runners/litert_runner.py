from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

_LITERT_IMPORT_ERROR: Exception | None = None
_TFLITE_INTERPRETER = None


class LiteRTRunner:
    """LiteRT/TFLite runner for edge CPU devices such as Raspberry Pi."""

    def __init__(self, model_path: str | Path, num_threads: int | None = None) -> None:
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.interpreter: Any | None = None
        self.input_details: list[dict[str, Any]] | None = None
        self.output_details: list[dict[str, Any]] | None = None

    def load_model(self) -> float:
        interpreter_cls = _resolve_interpreter_cls()
        if _TFLITE_INTERPRETER is None:
            raise RuntimeError(
                "LiteRT/TFLite runtime is unavailable. Install `tflite-runtime` "
                "or TensorFlow with Lite support."
            ) from _LITERT_IMPORT_ERROR
        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        kwargs = {"model_path": str(self.model_path)}
        if self.num_threads is not None:
            kwargs["num_threads"] = self.num_threads

        start = time.perf_counter()
        self.interpreter = interpreter_cls(**kwargs)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        return (time.perf_counter() - start) * 1000.0

    def warmup(self, input_tensor: np.ndarray, runs: int = 5) -> None:
        for _ in range(max(0, runs)):
            self.infer(input_tensor)

    def infer(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        if self.interpreter is None or not self.input_details or not self.output_details:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        prepared = self._prepare_input(input_tensor)
        input_index = self.input_details[0]["index"]

        start = time.perf_counter()
        self.interpreter.set_tensor(input_index, prepared)
        self.interpreter.invoke()
        outputs = [self.interpreter.get_tensor(detail["index"]) for detail in self.output_details]
        latency_ms = (time.perf_counter() - start) * 1000.0
        return outputs, latency_ms

    def get_runtime_name(self) -> str:
        return "LiteRT (TFLite)"

    def get_runtime_provider(self) -> str:
        if self.num_threads is None:
            return "CPU"
        return f"CPU (threads={self.num_threads})"

    def _prepare_input(self, input_tensor: np.ndarray) -> np.ndarray:
        if self.interpreter is None or not self.input_details:
            raise RuntimeError("Interpreter is not initialized.")

        detail = self.input_details[0]
        expected_dtype = detail["dtype"]

        # Shared preprocess outputs NCHW; many TFLite models expect NHWC.
        array = np.asarray(input_tensor)
        if array.ndim == 4:
            expected_shape = tuple(int(x) for x in detail["shape"])
            expects_nhwc = len(expected_shape) == 4 and expected_shape[-1] == 3
            if expects_nhwc and array.shape[1] == 3:
                array = np.transpose(array, (0, 2, 3, 1))

        if array.dtype != expected_dtype:
            if np.issubdtype(expected_dtype, np.integer):
                scale, zero_point = detail.get("quantization", (0.0, 0))
                if scale and scale > 0:
                    array = np.round(array / scale + zero_point).astype(expected_dtype)
                else:
                    array = array.astype(expected_dtype)
            else:
                array = array.astype(expected_dtype)

        array = np.ascontiguousarray(array)

        current_shape = tuple(int(x) for x in detail["shape"])
        desired_shape = tuple(array.shape)
        if current_shape != desired_shape:
            self.interpreter.resize_tensor_input(detail["index"], desired_shape, strict=False)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

        return array


def _resolve_interpreter_cls():
    global _TFLITE_INTERPRETER, _LITERT_IMPORT_ERROR
    if _TFLITE_INTERPRETER is not None:
        return _TFLITE_INTERPRETER

    try:
        from tflite_runtime.interpreter import Interpreter

        _TFLITE_INTERPRETER = Interpreter
        return _TFLITE_INTERPRETER
    except Exception as exc_a:  # pragma: no cover - depends on environment
        try:
            # LiteRT package (ai-edge-litert) exposes a TFLite-compatible Interpreter.
            from ai_edge_litert.interpreter import Interpreter

            _TFLITE_INTERPRETER = Interpreter
            return _TFLITE_INTERPRETER
        except Exception as exc_b:  # pragma: no cover - depends on environment
            try:
                import tensorflow as tf

                _TFLITE_INTERPRETER = tf.lite.Interpreter
                return _TFLITE_INTERPRETER
            except Exception as exc_c:  # pragma: no cover - depends on environment
                _LITERT_IMPORT_ERROR = RuntimeError(
                    "tflite_runtime import failed: "
                    f"{exc_a}; ai-edge-litert fallback failed: {exc_b}; "
                    f"tensorflow-lite fallback failed: {exc_c}"
                )
                return None
