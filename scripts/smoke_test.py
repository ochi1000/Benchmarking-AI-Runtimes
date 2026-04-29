from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runners.factory import create_runner
from utils.postprocess import summarize_outputs
from utils.preprocess import preprocess_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a one-shot smoke test for a selected runtime.")
    parser.add_argument("--runtime", required=True, help="ort | trt | ov | litert")
    parser.add_argument("--model", required=True, help="Path to runtime-specific model artifact.")
    parser.add_argument("--image", required=True, help="Path to one test image.")
    parser.add_argument("--imgsz", type=int, default=640, help="Preprocessing image size.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup inference runs.")
    parser.add_argument(
        "--providers",
        type=str,
        default="",
        help="Comma-separated ONNX Runtime providers, e.g. CUDAExecutionProvider,CPUExecutionProvider",
    )
    parser.add_argument("--ov_device", type=str, default="CPU", help="OpenVINO device, e.g. CPU")
    parser.add_argument("--num_threads", type=int, default=None, help="LiteRT CPU threads")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    providers = _parse_providers(args.providers)

    print("[INFO] Preprocessing input image")
    input_tensor = preprocess_image(args.image, image_size=args.imgsz)
    print("[INFO] Creating runtime runner")
    runner = create_runner(
        runtime=args.runtime,
        model_path=args.model,
        providers=providers,
        ov_device=args.ov_device,
        num_threads=args.num_threads,
    )

    print("[INFO] Loading model")
    load_time_ms = runner.load_model()
    print(f"[INFO] Warmup runs={args.warmup}")
    runner.warmup(input_tensor, runs=args.warmup)
    print("[INFO] Running one timed inference")
    outputs, latency_ms = runner.infer(input_tensor)

    payload = {
        "runtime_name": runner.get_runtime_name(),
        "runtime_provider": _safe_runtime_provider(runner),
        "model_path": str(Path(args.model).resolve()),
        "image_path": str(Path(args.image).resolve()),
        "load_time_ms": load_time_ms,
        "latency_ms": latency_ms,
        "output_metadata": summarize_outputs(outputs),
    }
    print(json.dumps(payload, indent=2))


def _parse_providers(raw: str) -> list[str] | None:
    providers = [x.strip() for x in raw.split(",") if x.strip()]
    return providers or None


def _safe_runtime_provider(runner: object) -> str | None:
    fn = getattr(runner, "get_runtime_provider", None)
    if callable(fn):
        return fn()
    return None


if __name__ == "__main__":
    main()
