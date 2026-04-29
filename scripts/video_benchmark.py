from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runners.factory import create_runner, normalize_runtime_name
from utils.metrics import calculate_throughput_fps, compute_latency_stats, save_csv, save_json
from utils.preprocess import preprocess_bgr_image
from utils.system_info import collect_system_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end video benchmark (deployment realism): "
            "capture/decode + preprocessing + inference."
        )
    )
    parser.add_argument("--runtime", required=True, help="ort | trt | ov | litert")
    parser.add_argument("--model", required=True, help="Path to model artifact for selected runtime")
    parser.add_argument(
        "--video",
        required=True,
        help=(
            "Video source path or camera index as string (e.g. '0'). "
            "Use files for reproducible cross-device comparisons."
        ),
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Preprocessing image size")
    parser.add_argument("--warmup", type=int, default=30, help="Warmup runs before timed loop")
    parser.add_argument(
        "--duration_sec",
        type=float,
        default=10.0,
        help="Benchmark duration in seconds. Use <=0 to process full stream/file.",
    )
    parser.add_argument("--max_frames", type=int, default=0, help="Optional cap on frames (0 disables cap)")
    parser.add_argument("--device_label", type=str, default="unspecified", help="e.g. raspberry_pi/intel_cpu/nvidia_gpu")
    parser.add_argument("--output", type=str, default="", help="Output JSON path or output directory")
    parser.add_argument(
        "--providers",
        type=str,
        default="",
        help="Comma-separated ONNX Runtime providers. Example: CUDAExecutionProvider,CPUExecutionProvider",
    )
    parser.add_argument("--ov_device", type=str, default="CPU", help="OpenVINO device label")
    parser.add_argument("--num_threads", type=int, default=None, help="LiteRT threads")
    args = parser.parse_args()

    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.max_frames < 0:
        parser.error("--max_frames must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    runtime_key = normalize_runtime_name(args.runtime)
    providers = _parse_providers(args.providers)
    video_source = _parse_video_source(args.video)

    runner = create_runner(
        runtime=runtime_key,
        model_path=args.model,
        providers=providers,
        ov_device=args.ov_device,
        num_threads=args.num_threads,
    )

    process = psutil.Process(os.getpid())
    rss_before_load_mb = _rss_mb(process)

    print(f"[INFO] Loading model for runtime={runtime_key}")
    load_time_ms = runner.load_model()
    rss_after_load_mb = _rss_mb(process)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.video}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    print("[INFO] Reading first frame for warmup bootstrap")
    first_read_start = time.perf_counter()
    ret, frame = cap.read()
    first_decode_ms = (time.perf_counter() - first_read_start) * 1000.0
    if not ret or frame is None:
        cap.release()
        raise RuntimeError("Video source yielded no frames.")

    prep_start = time.perf_counter()
    warmup_tensor = preprocess_bgr_image(frame, image_size=args.imgsz)
    first_preprocess_ms = (time.perf_counter() - prep_start) * 1000.0

    if args.warmup > 0:
        print(f"[INFO] Warmup runs={args.warmup}")
        runner.warmup(warmup_tensor, runs=args.warmup)

    e2e_latency_ms: list[float] = []
    decode_capture_ms: list[float] = []
    preprocess_ms: list[float] = []
    inference_ms: list[float] = []

    # Include the first frame in timed samples for consistency.
    _, infer_ms_first = runner.infer(warmup_tensor)
    first_e2e_ms = first_decode_ms + first_preprocess_ms + infer_ms_first
    e2e_latency_ms.append(first_e2e_ms)
    decode_capture_ms.append(first_decode_ms)
    preprocess_ms.append(first_preprocess_ms)
    inference_ms.append(infer_ms_first)

    rss_peak_mb = rss_after_load_mb

    print("[INFO] Running end-to-end timed video benchmark")
    loop_start = time.perf_counter()
    while True:
        if args.duration_sec > 0 and (time.perf_counter() - loop_start) >= args.duration_sec:
            break
        if args.max_frames > 0 and len(e2e_latency_ms) >= args.max_frames:
            break

        decode_start = time.perf_counter()
        ret, frame = cap.read()
        decode_ms = (time.perf_counter() - decode_start) * 1000.0
        if not ret or frame is None:
            break

        preprocess_start = time.perf_counter()
        input_tensor = preprocess_bgr_image(frame, image_size=args.imgsz)
        prep_ms = (time.perf_counter() - preprocess_start) * 1000.0

        _, infer_ms = runner.infer(input_tensor)
        total_e2e_ms = decode_ms + prep_ms + infer_ms

        decode_capture_ms.append(decode_ms)
        preprocess_ms.append(prep_ms)
        inference_ms.append(infer_ms)
        e2e_latency_ms.append(total_e2e_ms)

        rss_now = _rss_mb(process)
        if rss_now is not None and (rss_peak_mb is None or rss_now > rss_peak_mb):
            rss_peak_mb = rss_now

    cap.release()

    if not e2e_latency_ms:
        raise RuntimeError("No valid video frames were processed.")

    runtime_name = runner.get_runtime_name()
    runtime_provider = _safe_runtime_provider(runner)

    e2e_stats = compute_latency_stats(e2e_latency_ms)
    infer_stats = compute_latency_stats(inference_ms)
    preprocess_stats = compute_latency_stats(preprocess_ms)
    decode_stats = compute_latency_stats(decode_capture_ms)

    total_wall_s = max((time.perf_counter() - loop_start), 1e-9)
    throughput_e2e_fps = float(len(e2e_latency_ms) / total_wall_s)
    throughput_inference_fps = calculate_throughput_fps(inference_ms)

    system_info = collect_system_info(
        runtime_name=runtime_name,
        runtime_provider=runtime_provider,
        device_label=args.device_label,
    )
    memory_metrics = {
        "rss_before_load_mb": rss_before_load_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_peak_during_benchmark_mb": rss_peak_mb,
        "rss_delta_after_load_mb": _subtract_nullable(rss_after_load_mb, rss_before_load_mb),
    }

    payload: dict[str, Any] = {
        "benchmark_meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "benchmark_type": "video_end_to_end",
            "runtime_key": runtime_key,
            "runtime_name": runtime_name,
            "runtime_provider": runtime_provider,
            "model_path": str(Path(args.model).resolve()),
            "video_source": str(args.video),
            "device_label": args.device_label,
            "imgsz": args.imgsz,
            "warmup": args.warmup,
            "duration_sec_requested": args.duration_sec,
            "max_frames": args.max_frames,
            "frames_processed": len(e2e_latency_ms),
            "video_properties": {
                "source_fps": float(source_fps) if source_fps else None,
                "source_width": source_width,
                "source_height": source_height,
            },
        },
        "summary": {
            "runtime": runtime_name,
            "model_path": str(Path(args.model).resolve()),
            "load_time_ms": load_time_ms,
            "throughput_e2e_fps": throughput_e2e_fps,
            "throughput_inference_fps": throughput_inference_fps,
            "latency_stats_ms": {
                "end_to_end": e2e_stats,
                "inference_only": infer_stats,
                "preprocess_only": preprocess_stats,
                "decode_capture_only": decode_stats,
            },
            "memory_metrics_mb": memory_metrics,
            "deployment_complexity": _deployment_complexity(runtime_key),
            "system_info": system_info,
        },
        "latency_samples_ms": {
            "end_to_end": e2e_latency_ms,
            "inference_only": inference_ms,
            "preprocess_only": preprocess_ms,
            "decode_capture_only": decode_capture_ms,
        },
    }

    json_out, csv_out = _resolve_output_paths(args.output, runtime_key, args.device_label)
    save_json(json_out, payload)

    csv_row = {
        "timestamp_utc": payload["benchmark_meta"]["timestamp_utc"],
        "runtime_key": runtime_key,
        "runtime_name": runtime_name,
        "runtime_provider": runtime_provider,
        "device_label": args.device_label,
        "model_path": str(Path(args.model).resolve()),
        "video_source": args.video,
        "frames_processed": len(e2e_latency_ms),
        "duration_sec_requested": args.duration_sec,
        "load_time_ms": load_time_ms,
        "throughput_e2e_fps": throughput_e2e_fps,
        "throughput_inference_fps": throughput_inference_fps,
        "e2e_p50_ms": e2e_stats["p50_ms"],
        "e2e_p90_ms": e2e_stats["p90_ms"],
        "e2e_p99_ms": e2e_stats["p99_ms"],
        "inference_p50_ms": infer_stats["p50_ms"],
        "inference_p90_ms": infer_stats["p90_ms"],
        "inference_p99_ms": infer_stats["p99_ms"],
        "rss_before_load_mb": rss_before_load_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_peak_during_benchmark_mb": rss_peak_mb,
    }
    save_csv(csv_out, csv_row)

    print("[INFO] End-to-end video benchmark complete.")
    print(f"[INFO] JSON results: {json_out}")
    print(f"[INFO] CSV summary: {csv_out}")
    print(json.dumps(csv_row, indent=2))


def _parse_video_source(source: str) -> int | str:
    # Camera index if source is integer-like, else treat as path/URI.
    raw = source.strip()
    if raw.isdigit():
        return int(raw)
    return raw


def _resolve_output_paths(output_arg: str, runtime_key: str, device_label: str) -> tuple[Path, Path]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_arg:
        output_path = Path(output_arg)
        if output_path.suffix.lower() == ".json":
            json_out = output_path
            csv_out = output_path.with_suffix(".csv")
            return json_out, csv_out
        json_out = output_path / f"video_benchmark_{runtime_key}_{timestamp}.json"
        csv_out = output_path / f"video_benchmark_{runtime_key}_{timestamp}.csv"
        return json_out, csv_out

    result_root = PROJECT_ROOT / "results" / device_label
    json_out = result_root / f"video_benchmark_{runtime_key}_{timestamp}.json"
    csv_out = result_root / f"video_benchmark_{runtime_key}_{timestamp}.csv"
    return json_out, csv_out


def _parse_providers(raw: str) -> list[str] | None:
    providers = [p.strip() for p in raw.split(",") if p.strip()]
    return providers or None


def _safe_runtime_provider(runner: object) -> str | None:
    fn = getattr(runner, "get_runtime_provider", None)
    if callable(fn):
        return fn()
    return None


def _rss_mb(process: psutil.Process) -> float | None:
    try:
        return round(process.memory_info().rss / (1024 * 1024), 3)
    except Exception:
        return None


def _subtract_nullable(value_a: float | None, value_b: float | None) -> float | None:
    if value_a is None or value_b is None:
        return None
    return round(value_a - value_b, 3)


def _deployment_complexity(runtime_key: str) -> dict[str, Any]:
    rubric = {
        "ort": {
            "level": "low_to_medium",
            "notes": "Single wheel install on CPU; CUDA provider setup is moderate on NVIDIA systems.",
        },
        "ov": {
            "level": "medium",
            "notes": "OpenVINO runtime and model export folder handling required.",
        },
        "litert": {
            "level": "medium",
            "notes": "LiteRT package and possible quantization/input-layout handling required.",
        },
        "trt": {
            "level": "high",
            "notes": "TensorRT and CUDA stack are environment-specific; engine build often machine-specific.",
        },
    }
    return rubric.get(runtime_key, {"level": "unknown", "notes": "No rubric entry."})


if __name__ == "__main__":
    main()

