from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

# Export target map:
# - onnx      -> ONNX Runtime (Raspberry Pi CPU, Intel CPU, NVIDIA GPU with CUDA EP)
# - engine    -> TensorRT (NVIDIA GPU only; export usually must run on NVIDIA machine)
# - openvino  -> OpenVINO (Intel CPU)
# - tflite    -> LiteRT/TFLite (Raspberry Pi / edge CPU)
EXPORT_SPECS = {
    "onnx": {"format": "onnx", "target_subdir": "onnx"},
    "engine": {"format": "engine", "target_subdir": "tensorrt"},
    "openvino": {"format": "openvino", "target_subdir": "openvino"},
    "tflite": {"format": "tflite", "target_subdir": "tflite"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export pretrained YOLO11 model into runtime-specific formats."
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model checkpoint name/path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Fixed export image size.")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["onnx", "engine", "openvino", "tflite"],
        choices=list(EXPORT_SPECS.keys()),
        help="Export formats to generate.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="Root models directory (contains source/onnx/tensorrt/openvino/tflite).",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "_exports_tmp",
        help="Temporary export workspace before files are copied into final folders.",
    )
    parser.add_argument(
        "--trt_device",
        type=str,
        default="0",
        help="TensorRT export device index. Use only on NVIDIA-capable machines.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.workspace.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading source model: {args.model}")
    model = YOLO(args.model)
    model_name = Path(args.model).stem

    _save_source_checkpoint_if_available(model, args.models_dir / "source")

    for fmt in args.formats:
        spec = EXPORT_SPECS[fmt]
        export_format = spec["format"]
        target_dir = args.models_dir / spec["target_subdir"]
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[INFO] Exporting format='{export_format}' for target folder '{target_dir}'")
        if export_format == "engine":
            print(
                "[NOTE] TensorRT export is platform-specific and typically must be done "
                "on the NVIDIA GPU machine that will run inference."
            )
        if export_format == "tflite":
            print(
                "[NOTE] TFLite export may depend on local TensorFlow/Lite availability; "
                "run this on a compatible environment if export fails."
            )

        try:
            export_path = _export_one_format(
                model=model,
                export_format=export_format,
                imgsz=args.imgsz,
                workspace=args.workspace,
                run_name=f"{model_name}_{export_format}",
                trt_device=args.trt_device,
            )
            copied_to = _copy_export_to_target(export_path, target_dir)
            print(f"[OK] {export_format} export saved to: {copied_to}")
        except Exception as exc:
            print(f"[WARN] Export failed for format='{export_format}': {exc}")

    print("\n[INFO] Export process completed.")


def _export_one_format(
    model: YOLO,
    export_format: str,
    imgsz: int,
    workspace: Path,
    run_name: str,
    trt_device: str,
) -> Path:
    kwargs: dict[str, Any] = {
        "format": export_format,
        "imgsz": imgsz,
        "project": str(workspace),
        "name": run_name,
        "exist_ok": True,
    }
    if export_format == "engine":
        kwargs["device"] = trt_device

    export_result = model.export(**kwargs)
    export_path = _to_path(export_result)
    if not export_path.exists():
        raise FileNotFoundError(f"Exported artifact not found: {export_path}")
    return export_path


def _copy_export_to_target(export_path: Path, target_dir: Path) -> Path:
    destination = target_dir / export_path.name
    if destination.exists():
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()

    if export_path.is_dir():
        shutil.copytree(export_path, destination)
    else:
        shutil.copy2(export_path, destination)
    return destination


def _save_source_checkpoint_if_available(model: YOLO, source_dir: Path) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = getattr(model, "ckpt_path", None)
    if not ckpt_path:
        print("[WARN] Could not resolve downloaded source checkpoint path from Ultralytics model object.")
        return
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"[WARN] Reported checkpoint path does not exist: {ckpt_path}")
        return

    destination = source_dir / ckpt_path.name
    shutil.copy2(ckpt_path, destination)
    print(f"[OK] Source checkpoint copied to: {destination}")


def _to_path(export_result: Any) -> Path:
    if isinstance(export_result, Path):
        return export_result
    if isinstance(export_result, str):
        return Path(export_result)
    if isinstance(export_result, (list, tuple)) and export_result:
        first = export_result[0]
        if isinstance(first, (str, Path)):
            return Path(first)
    raise ValueError(f"Unexpected export result type: {type(export_result)}")


if __name__ == "__main__":
    main()

