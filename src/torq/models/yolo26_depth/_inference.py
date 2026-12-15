# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ...inference.runners import InferenceRunner, TFLiteInferenceRunner, VMFBInferenceRunner

# The range the depth head limits its log depth to before the exponential.
LOG_DEPTH_RANGE = (-4.0, 5.0)


@dataclass(frozen=True)
class DepthMetadata:
    """What the host needs to run the model: written next to it as ``<model>.json``."""

    model: str
    input_size: int
    output_size: int
    input_scale: float
    input_zero_point: int
    output_scale: float
    output_zero_point: int
    calibration_a: float
    calibration_b: float

    def save(self, path: str | os.PathLike):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | os.PathLike) -> "DepthMetadata":
        return cls(**json.loads(Path(path).read_text()))

    def depth_table(self) -> np.ndarray:
        """Depth in meters for each int8 output value, indexed by ``value + 128``."""
        log_depth = (np.arange(-128, 128, dtype=np.float32) - self.output_zero_point) * self.output_scale
        return np.exp(self.calibration_a * np.clip(log_depth, *LOG_DEPTH_RANGE) + self.calibration_b).astype(np.float32)


def load_image(path: str | os.PathLike, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Read an image as ``[size, size, 3]`` uint8 RGB; also return its original (width, height).

    As in the Ultralytics training pipeline, the image is stretched to a square without padding or antialiasing.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("YOLO26 depth reads images with OpenCV: pip install opencv-python-headless") from exc

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image '{path}'")
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized[:, :, ::-1], (image.shape[1], image.shape[0])


def preprocess(image_rgb: np.ndarray, metadata: DepthMetadata) -> np.ndarray:
    """``[S, S, 3]`` uint8 RGB, already resized to the model size -> ``[1, S, S, 3]`` int8."""
    x = np.round(image_rgb.astype(np.float32) / 255.0 / metadata.input_scale) + metadata.input_zero_point
    return np.clip(x, -128, 127).astype(np.int8)[None]


class Yolo26Depth:
    """Metric depth for a fixed square input size."""

    def __init__(self, runner: InferenceRunner, metadata: DepthMetadata):
        self._runner = runner
        self._table = metadata.depth_table()
        self.metadata = metadata

    @classmethod
    def load(cls, model_path: str | os.PathLike, *, n_threads: int | None = None) -> "Yolo26Depth":
        model_path = Path(model_path)
        metadata_path = model_path.with_suffix(".json")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata '{metadata_path}' not found")
        if model_path.suffix == ".tflite":
            runner = TFLiteInferenceRunner(model_path, n_threads=n_threads)
        elif model_path.suffix == ".vmfb":
            runner = VMFBInferenceRunner(model_path, n_threads=n_threads, device_uri="torq")
        else:
            raise ValueError(f"Unsupported model type '{model_path.suffix}', expected .tflite or .vmfb")
        return cls(runner, DepthMetadata.load(metadata_path))

    @property
    def size(self) -> int:
        return self.metadata.input_size

    @property
    def last_infer_time(self) -> float:
        return self._runner.infer_time_ms

    def run(self, image_rgb: np.ndarray) -> np.ndarray:
        """``[S, S, 3]`` uint8 RGB -> ``[S/4, S/4]`` float32 depth in meters."""
        out = np.asarray(self._runner.infer([preprocess(image_rgb, self.metadata)])[0])
        side = self.metadata.output_size
        return self._table[out.reshape(side, side).astype(np.int16) + 128]
