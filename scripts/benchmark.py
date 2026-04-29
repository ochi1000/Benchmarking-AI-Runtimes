from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runners.factory import create_runner, normalize_runtime_name
from utils.metrics import (
    calculate_throughput_fps,
    compute_latency_stats,
    create_summary_dict,
    save_csv,
    save_json,
)
from utils.preprocess import preprocess_images
from utils.system_info import collect_system_info

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-runtime inference benchmark harness.")
    parser.add_argument("--runtime", required=True, help="ort | trt | ov | litert")
    parser.add_argument("--model", required=True, help="Path to model artifact for selected runtime")
    parser.add_argument("--image", type=str, default=None, help="Single image path")
    parser.add_argument("--image_dir", type=str, default=None, help="Directory of images")
    parser.add_argument("--imgsz", type=int, default=640, help="Preprocessing image size")
    parser.add_argument("--repetitions", type=int, default=100, help="Timed inference repetitions")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup inference runs")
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
    if bool(args.image) == bool(args.image_dir):
        parser.error("Provide exactly one of --image or --image_dir.")
    if args.repetitions <= 0:
        parser.error("--repetitions must be > 0")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    runtime_key = normalize_runtime_name(args.runtime)
    providers = _parse_providers(args.providers)
    image_paths = _collect_image_paths(args.image, args.image_dir)
    if not image_paths:
        raise ValueError("No input images found for benchmark.")

    print(f"[INFO] Preprocessing {len(image_paths)} image(s) with size={args.imgsz} (outside timed block)")
    input_tensors = preprocess_images(image_paths, image_size=args.imgsz)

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

    if args.warmup > 0:
        print(f"[INFO] Warmup runs={args.warmup}")
        runner.warmup(input_tensors[0], runs=args.warmup)

    print(f"[INFO] Running timed benchmark repetitions={args.repetitions}")
    latency_samples_ms: list[float] = []
    rss_peak_mb = rss_after_load_mb

    for idx in range(args.repetitions):
        tensor = input_tensors[idx % len(input_tensors)]
        _, latency_ms = runner.infer(tensor)
        latency_samples_ms.append(latency_ms)

        rss_now = _rss_mb(process)
        if rss_now is not None and (rss_peak_mb is None or rss_now > rss_peak_mb):
            rss_peak_mb = rss_now

    latency_stats = compute_latency_stats(latency_samples_ms)
    throughput_fps = calculate_throughput_fps(latency_samples_ms)

    runtime_name = runner.get_runtime_name()
    runtime_provider = _safe_runtime_provider(runner)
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
    complexity = _deployment_complexity(runtime_key)

    summary = create_summary_dict(
        runtime=runtime_name,
        model_path=str(Path(args.model).resolve()),
        load_time_ms=load_time_ms,
        latency_stats=latency_stats,
        throughput_fps=throughput_fps,
        memory_metrics_mb=memory_metrics,
        deployment_complexity=complexity,
        system_info=system_info,
    )

    result_payload: dict[str, Any] = {
        "benchmark_meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "runtime_key": runtime_key,
            "runtime_name": runtime_name,
            "runtime_provider": runtime_provider,
            "model_path": str(Path(args.model).resolve()),
            "device_label": args.device_label,
            "imgsz": args.imgsz,
            "repetitions": args.repetitions,
            "warmup": args.warmup,
            "num_input_images": len(image_paths),
            "input_images": [str(Path(p).resolve()) for p in image_paths],
        },
        "summary": summary,
        "latency_samples_ms": latency_samples_ms,
    }

    json_out, csv_out = _resolve_output_paths(
        output_arg=args.output,
        runtime_key=runtime_key,
        device_label=args.device_label,
    )
    save_json(json_out, result_payload)

    csv_summary_row = {
        "timestamp_utc": result_payload["benchmark_meta"]["timestamp_utc"],
        "runtime_key": runtime_key,
        "runtime_name": runtime_name,
        "runtime_provider": runtime_provider,
        "device_label": args.device_label,
        "model_path": str(Path(args.model).resolve()),
        "load_time_ms": load_time_ms,
        "throughput_fps": throughput_fps,
        "latency_mean_ms": latency_stats["mean_ms"],
        "latency_std_ms": latency_stats["std_ms"],
        "latency_p50_ms": latency_stats["p50_ms"],
        "latency_p90_ms": latency_stats["p90_ms"],
        "latency_p99_ms": latency_stats["p99_ms"],
        "rss_before_load_mb": rss_before_load_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_peak_during_benchmark_mb": rss_peak_mb,
    }
    save_csv(csv_out, csv_summary_row)

    print("[INFO] Benchmark complete.")
    print(f"[INFO] JSON results: {json_out}")
    print(f"[INFO] CSV summary: {csv_out}")
    print(json.dumps(csv_summary_row, indent=2))


def _collect_image_paths(single_image: str | None, image_dir: str | None) -> list[Path]:
    if single_image:
        image_path = Path(single_image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return [image_path]

    directory = Path(image_dir or "")
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected directory for --image_dir: {directory}")

    paths = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    return paths


def _resolve_output_paths(output_arg: str, runtime_key: str, device_label: str) -> tuple[Path, Path]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_arg:
        output_path = Path(output_arg)
        if output_path.suffix.lower() == ".json":
            json_out = output_path
            csv_out = output_path.with_suffix(".csv")
            return json_out, csv_out
        json_out = output_path / f"benchmark_{runtime_key}_{timestamp}.json"
        csv_out = output_path / f"benchmark_{runtime_key}_{timestamp}.csv"
        return json_out, csv_out

    results_root = PROJECT_ROOT / "results" / device_label
    json_out = results_root / f"benchmark_{runtime_key}_{timestamp}.json"
    csv_out = results_root / f"benchmark_{runtime_key}_{timestamp}.csv"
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
    # Qualitative proxy metric recorded alongside measured runtime metrics.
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

