from __future__ import annotations

from typing import Any

import numpy as np


def summarize_outputs(outputs: list[Any] | tuple[Any, ...] | Any) -> list[dict[str, Any]]:
    """
    Return lightweight output tensor metadata for smoke tests and logs.
    """
    if outputs is None:
        return []

    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]

    metadata: list[dict[str, Any]] = []
    for idx, output in enumerate(outputs):
        array = np.asarray(output)
        metadata.append(
            {
                "index": idx,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "num_elements": int(array.size),
            }
        )
    return metadata

