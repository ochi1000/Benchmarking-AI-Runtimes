# AI Inference Runtime Benchmarking Suite

**"Benchmarking AI Inference Runtimes: YOLO11n Performance Across Multiple Platforms"**

## Project Overview

This repository is a comprehensive benchmarking harness designed to evaluate and compare the performance of different AI inference runtimes executing the **YOLO11n** object detection model across diverse hardware platforms. It provides a standardized methodology for measuring inference latency, throughput, and resource utilization across heterogeneous compute environments.

### Key Features

- **Multi-Runtime Support**: Benchmark ONNX Runtime, TensorRT, OpenVINO, and LiteRT/TFLite
- **Multi-Platform Testing**: Compare performance across Raspberry Pi, Intel CPUs, and NVIDIA GPUs
- **Standardized Methodology**: Consistent preprocessing pipeline and timing methodology
- **Real-World Scenarios**: Includes image and video inference benchmarking
- **Comprehensive Metrics**: CPU/GPU utilization, memory consumption, inference latency, and throughput
- **Model Export Pipeline**: Automated export of YOLO11n to all runtime-specific formats

### Use Cases

- **Hardware Selection**: Evaluate which runtime/hardware combination best suits your deployment needs
- **Optimization**: Identify performance bottlenecks and optimization opportunities for specific platforms
- **Cross-Platform Comparison**: Understand trade-offs between different runtimes and hardware targets
- **Production Planning**: Make informed decisions about edge vs. cloud deployment strategies

## Scope and study constraints

- Common workload: pretrained `YOLO11n` model family.
- Common preprocessing assumptions: fixed-size input (default `640x640`), shared pipeline.
- Primary focus: **runtime/system metrics**, not detection accuracy.
- Main benchmark timing: **pure inference** (preprocessing is outside timed loop).
- Warmup runs are required before timed repetitions.
- End-to-end timing can be added as an optional extension.

## Hardware-runtime mapping

- Raspberry Pi:
  - ONNX Runtime (CPUExecutionProvider)
  - LiteRT/TFLite
- Intel CPU:
  - ONNX Runtime (CPUExecutionProvider)
  - OpenVINO
- NVIDIA GPU:
  - ONNX Runtime (CUDAExecutionProvider)
  - TensorRT

## Project layout

```text
runtime_benchmark/
  assets/
    images/
    labels/
    videos/
  models/
    source/
    onnx/
    tensorrt/
    openvino/
    tflite/
  runners/
    ort_runner.py
    trt_runner.py
    ov_runner.py
    litert_runner.py
    factory.py
  utils/
    preprocess.py
    postprocess.py
    metrics.py
    system_info.py
  scripts/
    export_models.py
    smoke_test.py
    benchmark.py
    video_benchmark.py
  results/
    raspberry_pi/
    intel_cpu/
    nvidia_gpu/
  requirements/
    base.txt
    raspberry_pi.txt
    intel_cpu.txt
    nvidia_gpu.txt
  requirements.txt
  README.md
```

## Environment setup

Use a fresh Python virtual environment on each target machine.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
```

Install dependencies per platform:

- Raspberry Pi:
  - `pip install -r requirements/raspberry_pi.txt`
  - Python 3.13 environments use `ai-edge-litert` (LiteRT) instead of `tflite-runtime`.
- Intel CPU:
  - `pip install -r requirements/intel_cpu.txt`
- NVIDIA GPU:
  - `pip install -r requirements/nvidia_gpu.txt`
  - TensorRT is pinned to `tensorrt-cu12` for CUDA 12.x compatibility.
  - If TensorRT wheel installation fails, install TensorRT from NVIDIA distribution docs.

## 1) Export YOLO11n to all runtime targets

Run from `runtime_benchmark/`:

```bash
python scripts/export_models.py --model yolo11n.pt --imgsz 640
```

Notes:

- TensorRT export (`format=engine`) is typically machine-specific and should be done on the NVIDIA host.
- LiteRT/TFLite export may require environment-specific TensorFlow/Lite dependencies.
- For stable TFLite export, a Python 3.11 export environment is recommended.
- Exports are copied into:
  - `models/onnx/`
  - `models/tensorrt/`
  - `models/openvino/`
  - `models/tflite/`

## 2) Smoke test one runtime/model/image

Example ONNX Runtime CPU smoke test:

```bash
python scripts/smoke_test.py \
  --runtime ort \
  --model models/onnx/<your_model>.onnx \
  --image assets/images/test.jpg \
  --providers CPUExecutionProvider
```

Example OpenVINO smoke test:

```bash
python scripts/smoke_test.py \
  --runtime ov \
  --model models/openvino/<openvino_export_dir_or_xml> \
  --image assets/images/test.jpg \
  --ov_device CPU
```

The smoke test prints:

- runtime name
- runtime provider/device
- model load time
- one-inference latency
- output tensor metadata (shape/dtype/size)

## 3) Run benchmark

Single image benchmark:

```bash
python scripts/benchmark.py \
  --runtime ort \
  --model models/onnx/<your_model>.onnx \
  --image assets/images/test.jpg \
  --repetitions 200 \
  --warmup 20 \
  --device_label intel_cpu \
  --providers CPUExecutionProvider
```

Image directory benchmark:

```bash
python scripts/benchmark.py \
  --runtime litert \
  --model models/tflite/<your_model>.tflite \
  --image_dir assets/images \
  --repetitions 300 \
  --warmup 30 \
  --device_label raspberry_pi
```

## 4) Optional end-to-end video benchmark (deployment realism)

Use this script when you want realistic pipeline timing that includes:

- capture/decode
- preprocessing
- inference

This is intentionally separate from `scripts/benchmark.py` so your primary
inference-only results remain academically clean.

Example with a video file:

```bash
python scripts/video_benchmark.py \
  --runtime ort \
  --model models/onnx/<your_model>.onnx \
  --video assets/videos/sample.mp4 \
  --duration_sec 10 \
  --imgsz 640 \
  --warmup 30 \
  --device_label nvidia_gpu \
  --providers CUDAExecutionProvider,CPUExecutionProvider
```

Example with a live camera (device index `0`):

```bash
python scripts/video_benchmark.py \
  --runtime litert \
  --model models/tflite/<your_model>.tflite \
  --video 0 \
  --duration_sec 10 \
  --imgsz 640 \
  --warmup 30 \
  --device_label raspberry_pi
```

Outputs include both:

- end-to-end latency stats (`end_to_end`)
- inference-only latency stats (`inference_only`)

This lets you compare runtime speed and deployment realism side-by-side.

## Result format

Benchmark outputs include:

- `load_time_ms` (model initialization time)
- raw `latency_samples_ms`
- latency statistics: `p50`, `p90`, `p99`, `mean`, `std`, `min`, `max`
- `throughput_fps`
- process memory metrics (`rss_before_load`, `rss_after_load`, peak during benchmark)
- system metadata (OS/CPU/RAM/Python/runtime/provider/GPU-if-available)
- qualitative deployment complexity rubric entry

Results are saved as:

- JSON (full record including raw latency samples)
- CSV (flat summary row)

Default output directory:

- `results/<device_label>/`

Custom output:

- `--output <path/to/file.json>` or `--output <directory>`

## Extensibility

- Add additional YOLO11 variants by exporting new checkpoints and reusing existing scripts.
- Keep preprocessing fixed to preserve cross-runtime fairness.
- Add optional end-to-end timing as an extra metric block without replacing pure inference timing.
- Extend runner modules while preserving interface:
  - `load_model()`
  - `warmup()`
  - `infer()`
  - `get_runtime_name()`

## Runtime integration caveats

- TensorRT is implemented with an interface-compatible baseline and TODO notes for advanced deployment setups.
- OpenVINO and LiteRT runners are robust but can still require environment-specific package/config adjustments.
- ONNX Runtime supports both CPU and CUDA providers via `--providers`.
