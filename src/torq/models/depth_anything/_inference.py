# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import os
from pathlib import Path

import ml_dtypes
import numpy as np

from . import IMAGE_MEAN, IMAGE_STD
from ...inference.runners import InferenceRunner, ORTInferenceRunner, VMFBInferenceRunner


def preprocess(image_rgb: np.ndarray) -> np.ndarray:
    """``[S,S,3]`` uint8 RGB (already resized to the model size) -> normalized ``[1,3,S,S]`` float32."""
    x = (image_rgb.astype(np.float32) / 255.0 - np.array(IMAGE_MEAN, np.float32)) / np.array(IMAGE_STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class DepthAnything:
    """Relative depth (larger = nearer) for a fixed square input size."""

    def __init__(self, runner: InferenceRunner, size: int, *, bf16_io: bool = False):
        self._runner = runner
        self._size = size
        self._bf16_io = bf16_io

    @classmethod
    def from_onnx(cls, model_path: str | os.PathLike, size: int, *, n_threads: int | None = None):
        return cls(ORTInferenceRunner(model_path, n_threads=n_threads), size)

    @classmethod
    def from_vmfb(cls, model_path: str | os.PathLike, size: int, *, n_threads: int | None = None):
        # Compiled with --torq-convert-io-dtype: the vmfb takes and returns bf16.
        return cls(VMFBInferenceRunner(model_path, n_threads=n_threads, device_uri="torq"), size, bf16_io=True)

    @classmethod
    def load(cls, model_path: str | os.PathLike, size: int, *, n_threads: int | None = None):
        suffix = Path(model_path).suffix
        if suffix == ".onnx":
            return cls.from_onnx(model_path, size, n_threads=n_threads)
        if suffix == ".vmfb":
            return cls.from_vmfb(model_path, size, n_threads=n_threads)
        raise ValueError(f"Unsupported model type '{suffix}', expected .onnx or .vmfb")

    @property
    def size(self) -> int:
        return self._size

    @property
    def last_infer_time(self) -> float:
        return self._runner.infer_time_ms

    def run(self, pixel_values: np.ndarray) -> np.ndarray:
        """Normalized ``[1,3,S,S]`` float32 -> ``[S,S]`` float32 depth."""
        x = pixel_values.astype(ml_dtypes.bfloat16 if self._bf16_io else np.float32)
        y = np.asarray(self._runner.infer({"pixel_values": x})[0])
        if y.dtype.kind == "V":  # bf16 read back without a numpy dtype
            y = y.view(ml_dtypes.bfloat16)
        return y.astype(np.float32).reshape(self._size, self._size)
