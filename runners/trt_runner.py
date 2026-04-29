from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any

import numpy as np

_TRT_AVAILABLE = True
_TRT_IMPORT_ERROR: Exception | None = None

try:
    import tensorrt as trt
    import pycuda.driver as cuda
except Exception as exc:  # pragma: no cover - depends on environment
    _TRT_AVAILABLE = False
    _TRT_IMPORT_ERROR = exc
    trt = None
    cuda = None

_PYCUDA_AUTOINIT = None


class TensorRTRunner:
    """
    TensorRT runner.

    This module is intentionally conservative because TensorRT setup is highly
    environment-sensitive. The class is interface-compatible with other runners
    and provides a practical baseline implementation for single-input engines.
    """

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.logger: Any | None = None
        self.runtime: Any | None = None
        self.engine: Any | None = None
        self.context: Any | None = None
        self.stream: Any | None = None
        self.uses_tensor_api: bool = False
        self.input_binding_indices: list[int] = []
        self.output_binding_indices: list[int] = []
        self.input_tensor_names: list[str] = []
        self.output_tensor_names: list[str] = []
        self.engine_metadata: dict[str, Any] | None = None

    def load_model(self) -> float:
        """Load TensorRT engine and return initialization time in milliseconds."""
        if not _TRT_AVAILABLE:
            raise RuntimeError(
                "TensorRT dependencies are unavailable. Install `tensorrt` and `pycuda` "
                "on an NVIDIA-enabled environment."
            ) from _TRT_IMPORT_ERROR
        if not self.model_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.model_path}")

        start = time.perf_counter()
        # Lazy context initialization to avoid side effects when this module is imported.
        global _PYCUDA_AUTOINIT
        if _PYCUDA_AUTOINIT is None:
            import pycuda.autoinit as pycuda_autoinit  # noqa: F401

            _PYCUDA_AUTOINIT = pycuda_autoinit

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with self.model_path.open("rb") as f:
            packed_bytes = f.read()
        engine_bytes, self.engine_metadata = _extract_engine_bytes(packed_bytes)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.model_path}")

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.uses_tensor_api = hasattr(self.engine, "num_io_tensors")
        if self.uses_tensor_api:
            self._init_tensor_api_io()
        else:
            self._init_binding_api_io()
        return (time.perf_counter() - start) * 1000.0

    def warmup(self, input_tensor: np.ndarray, runs: int = 5) -> None:
        for _ in range(max(0, runs)):
            self.infer(input_tensor)

    def infer(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        """
        Execute one inference call.

        TODO for advanced deployments:
        - Reuse pre-allocated buffers for lower overhead.
        - Support multi-input engines and shape tensor bindings.
        - Add optional FP16/INT8 calibrations and plugin support checks.
        """
        if not _TRT_AVAILABLE or self.context is None or self.engine is None or self.stream is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        if self.uses_tensor_api:
            return self._infer_tensor_api(input_tensor)
        return self._infer_binding_api(input_tensor)

    def get_runtime_name(self) -> str:
        return "TensorRT"

    def get_runtime_provider(self) -> str:
        return "CUDA"

    def _init_binding_api_io(self) -> None:
        self.input_binding_indices = [
            idx for idx in range(self.engine.num_bindings) if self.engine.binding_is_input(idx)
        ]
        self.output_binding_indices = [
            idx for idx in range(self.engine.num_bindings) if not self.engine.binding_is_input(idx)
        ]
        if len(self.input_binding_indices) != 1:
            raise NotImplementedError("Current TensorRT runner supports single-input engines only.")

    def _init_tensor_api_io(self) -> None:
        self.input_tensor_names = []
        self.output_tensor_names = []
        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_tensor_names.append(name)
            else:
                self.output_tensor_names.append(name)
        if len(self.input_tensor_names) != 1:
            raise NotImplementedError("Current TensorRT runner supports single-input engines only.")

    def _infer_binding_api(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        input_index = self.input_binding_indices[0]
        input_dtype = trt.nptype(self.engine.get_binding_dtype(input_index))
        host_input = np.ascontiguousarray(input_tensor.astype(input_dtype))

        engine_shape = tuple(self.engine.get_binding_shape(input_index))
        if any(dim < 0 for dim in engine_shape):
            self.context.set_binding_shape(input_index, host_input.shape)
        runtime_input_shape = tuple(self.context.get_binding_shape(input_index))
        if tuple(host_input.shape) != runtime_input_shape:
            host_input = host_input.reshape(runtime_input_shape)

        bindings: list[int] = [0] * self.engine.num_bindings
        device_allocations: list[Any] = []
        output_specs: list[tuple[np.ndarray, Any, tuple[int, ...]]] = []

        d_input = cuda.mem_alloc(host_input.nbytes)
        bindings[input_index] = int(d_input)
        device_allocations.append(d_input)

        for out_idx in self.output_binding_indices:
            out_shape = tuple(self.context.get_binding_shape(out_idx))
            out_dtype = trt.nptype(self.engine.get_binding_dtype(out_idx))
            out_host = np.empty(int(trt.volume(out_shape)), dtype=out_dtype)
            d_output = cuda.mem_alloc(out_host.nbytes)
            bindings[out_idx] = int(d_output)
            device_allocations.append(d_output)
            output_specs.append((out_host, d_output, out_shape))

        start = time.perf_counter()
        cuda.memcpy_htod_async(d_input, host_input, self.stream)
        ok = self.context.execute_async_v2(bindings=bindings, stream_handle=self.stream.handle)
        if not ok:
            raise RuntimeError("TensorRT inference execution failed.")

        for out_host, d_output, _ in output_specs:
            cuda.memcpy_dtoh_async(out_host, d_output, self.stream)
        self.stream.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000.0

        outputs = [out_host.reshape(out_shape) for out_host, _, out_shape in output_specs]
        _free_cuda_allocations(device_allocations)
        return outputs, latency_ms

    def _infer_tensor_api(self, input_tensor: np.ndarray) -> tuple[list[np.ndarray], float]:
        input_name = self.input_tensor_names[0]
        input_dtype = trt.nptype(self.engine.get_tensor_dtype(input_name))
        host_input = np.ascontiguousarray(input_tensor.astype(input_dtype))

        engine_shape = tuple(self.engine.get_tensor_shape(input_name))
        if any(dim < 0 for dim in engine_shape):
            self.context.set_input_shape(input_name, host_input.shape)
        runtime_input_shape = tuple(self.context.get_tensor_shape(input_name))
        if tuple(host_input.shape) != runtime_input_shape:
            host_input = host_input.reshape(runtime_input_shape)

        device_allocations: list[Any] = []
        d_input = cuda.mem_alloc(host_input.nbytes)
        device_allocations.append(d_input)
        self.context.set_tensor_address(input_name, int(d_input))

        output_specs: list[tuple[np.ndarray, Any, tuple[int, ...], str]] = []
        for out_name in self.output_tensor_names:
            out_shape = tuple(self.context.get_tensor_shape(out_name))
            out_dtype = trt.nptype(self.engine.get_tensor_dtype(out_name))
            out_host = np.empty(int(trt.volume(out_shape)), dtype=out_dtype)
            d_output = cuda.mem_alloc(out_host.nbytes)
            device_allocations.append(d_output)
            self.context.set_tensor_address(out_name, int(d_output))
            output_specs.append((out_host, d_output, out_shape, out_name))

        start = time.perf_counter()
        cuda.memcpy_htod_async(d_input, host_input, self.stream)
        ok = self.context.execute_async_v3(stream_handle=self.stream.handle)
        if not ok:
            _free_cuda_allocations(device_allocations)
            raise RuntimeError("TensorRT inference execution failed.")

        for out_host, d_output, _, _ in output_specs:
            cuda.memcpy_dtoh_async(out_host, d_output, self.stream)
        self.stream.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000.0

        outputs = [out_host.reshape(out_shape) for out_host, _, out_shape, _ in output_specs]
        _free_cuda_allocations(device_allocations)
        return outputs, latency_ms


def _free_cuda_allocations(buffers: list[Any]) -> None:
    for buffer in buffers:
        try:
            buffer.free()
        except Exception:
            pass


def _extract_engine_bytes(raw: bytes) -> tuple[bytes, dict[str, Any] | None]:
    """
    Handle both raw TensorRT plan files and Ultralytics packed engine files.

    Ultralytics engine exports can prefix the binary with:
    - 4-byte little-endian metadata length
    - JSON metadata payload
    - raw TensorRT engine bytes
    """
    if len(raw) < 8:
        return raw, None

    meta_len = int.from_bytes(raw[:4], byteorder="little", signed=False)
    if meta_len <= 0 or meta_len > len(raw) - 4:
        return raw, None

    meta_blob = raw[4 : 4 + meta_len]
    if not meta_blob.startswith(b"{"):
        return raw, None

    try:
        metadata = json.loads(meta_blob.decode("utf-8"))
    except Exception:
        return raw, None

    engine_blob = raw[4 + meta_len :]
    if not engine_blob:
        return raw, None
    return engine_blob, metadata
