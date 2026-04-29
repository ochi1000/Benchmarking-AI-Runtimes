from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Load an image from disk in BGR format."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return image


def preprocess_bgr_image(image_bgr: np.ndarray, image_size: int = 640) -> np.ndarray:
    """
    Shared preprocessing pipeline for all runtimes.

    Steps:
    1. BGR -> RGB
    2. Resize to fixed square size (default 640x640)
    3. Normalize to float32 in [0, 1]
    4. HWC -> CHW
    5. Add batch dimension -> NCHW
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    batched = np.expand_dims(chw, axis=0)
    return np.ascontiguousarray(batched, dtype=np.float32)


def preprocess_image(image_path: str | Path, image_size: int = 640) -> np.ndarray:
    """Load an image path and return a preprocessed NCHW tensor."""
    image_bgr = load_image_bgr(image_path)
    return preprocess_bgr_image(image_bgr, image_size=image_size)


def preprocess_images(image_paths: Iterable[str | Path], image_size: int = 640) -> list[np.ndarray]:
    """Convenience helper for batch preprocessing outside timed inference loops."""
    return [preprocess_image(path, image_size=image_size) for path in image_paths]

