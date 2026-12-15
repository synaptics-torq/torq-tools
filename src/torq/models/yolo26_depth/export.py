# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Ultralytics YOLO26 depth -> int8 TFLite -> NSS-only Torq VMFB.

``ultralytics``, ``onnx2tf`` and ``tensorflow`` are only needed here, see README.md for an environment.
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs

from . import DEFAULT_SIZE, STRIDE, add_yolo26_depth_export_args
from ._inference import LOG_DEPTH_RANGE, DepthMetadata, Yolo26Depth, load_image
from ._quantize import N_RANGE_IMAGES, calibrate, narrow_silu_ranges, quantize_int8
from ._surgery import cut_at_log_depth, replace_align_corners_resize
from ...utils.compile import compile_mlir_for_vm
from ...utils.logging import configure_logging
from ...utils.ort import make_cpu_session

logger = logging.getLogger("YOLO26-depth")

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
ONNX2TF_SAMPLES = "calibration_image_sample_data_20x128x128x3_float32.npy"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
# Slicing stays on: the convolutions of the depth head gain about a quarter from the second slice.
COMPILE_FLAGS = ["--torq-hw=SL2610", "--torq-disable-css", "--torq-disable-host"]
N_VALIDATION_IMAGES = 16
MIN_CORRELATION = 0.97


class Yolo26DepthExporter:
    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        model_size: str = "n",
        *,
        weights: str | os.PathLike | None = None,
        calib_dir: str | os.PathLike | None = None,
        models_dir: str | os.PathLike = "models",
    ):
        if size <= 0 or size % STRIDE:
            raise ValueError(f"Input size {size} is not a positive multiple of {STRIDE}")
        self._size = size
        self._name = f"yolo26{model_size}_depth_{size}"
        self._checkpoint = f"yolo26{model_size}-depth"
        base = Path(models_dir) / "Ultralytics" / self._checkpoint
        self._source_dir = base / "source"
        self._export_dir = base / "export" / "int8" / f"static_{size}"
        self._weights = Path(weights) if weights else self._source_dir / f"{self._checkpoint}.pt"
        self._calib_dir = Path(calib_dir) if calib_dir else None
        self._source_dir.mkdir(parents=True, exist_ok=True)
        self._export_dir.mkdir(parents=True, exist_ok=True)

    @property
    def tflite_path(self) -> Path:
        return self._export_dir / f"{self._name}.tflite"

    @property
    def onnx_path(self) -> Path:
        return self._export_dir / f"{self._name}_fp32.onnx"

    @property
    def vmfb_path(self) -> Path:
        return self.tflite_path.with_suffix(".vmfb")

    def export_onnx(self) -> tuple[float, float]:
        """Write the fp32 model cut at the log depth; return the calibration ``(a, b)`` of the checkpoint."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("The YOLO26 depth export needs ultralytics >= 8.4.104, see the model README") from exc

        # YOLO() downloads a known checkpoint to the path it is given.
        yolo = YOLO(str(self._weights))
        head = yolo.model.model[-1]
        if type(head).__name__ != "Depth":
            raise ValueError(f"'{self._weights}' is not a YOLO26 depth checkpoint")
        calibration = float(head.cal_a), float(head.cal_b)
        raw = Path(yolo.export(format="onnx", imgsz=self._size, opset=17, simplify=True, dynamic=False))

        graph = gs.import_onnx(onnx.load(raw))
        raw.unlink()
        graph.name = "main"
        cut_at_log_depth(graph)
        replaced = replace_align_corners_resize(graph)
        onnx.save(gs.export_onnx(graph), self.onnx_path)
        logger.info("Wrote '%s' (%d upsamples replaced)", self.onnx_path, replaced)
        return calibration

    def _calibration_images(self) -> list[Path]:
        directory = self._calib_dir
        if directory is None:
            directory = self._source_dir / "coco128"
            if not directory.is_dir():
                logger.info("Downloading COCO128 calibration images...")
                archive = self._source_dir / "coco128.zip"
                urllib.request.urlretrieve(COCO128_URL, archive)
                with zipfile.ZipFile(archive) as zf:
                    zf.extractall(self._source_dir)
                archive.unlink()
        images = sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise FileNotFoundError(f"No calibration images in '{directory}'")
        return images

    def _load_image(self, path: Path, size: int | None = None) -> np.ndarray:
        size = size or self._size
        return load_image(path, size)[0]

    def quantize(self):
        """fp32 ONNX -> int8 TFLite with int8 NHWC input and output."""
        saved_model = self._export_dir / "saved_model"
        shutil.rmtree(saved_model, ignore_errors=True)
        images = self._calibration_images()
        env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "TF_USE_LEGACY_KERAS": "1"}
        cmd = [
            sys.executable, "-m", "onnx2tf", "-i", str(self.onnx_path.resolve()), "-o", str(saved_model.resolve()),
            "-n", "-osd",
        ]
        logger.info("Converting to TensorFlow: %s", " ".join(cmd))
        with tempfile.TemporaryDirectory() as work_dir:
            # onnx2tf checks its layout changes on sample images, which it downloads unless they are in the working
            # directory.
            samples = [self._load_image(images[i % len(images)], 128) for i in range(20)]
            np.save(Path(work_dir) / ONNX2TF_SAMPLES, np.stack(samples).astype(np.float32) / 255.0)
            result = subprocess.run(
                cmd, cwd=work_dir, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError("onnx2tf failed:\n    " + "\n    ".join(result.stdout.strip().splitlines()[-20:]))

        def samples(limit: int | None = None):
            return (self._load_image(path).astype(np.float32)[None] / 255.0 for path in images[:limit])

        logger.info("Quantizing to int8 with %d calibration images...", len(images))
        calibrated, n_silus = narrow_silu_ranges(calibrate(saved_model, samples), samples(N_RANGE_IMAGES))
        logger.info("Narrowed the ranges of %d SiLUs", n_silus)
        self.tflite_path.write_bytes(quantize_int8(calibrated))
        shutil.rmtree(saved_model)

    def write_metadata(self, calibration: tuple[float, float]):
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(str(self.tflite_path))
        (inp,), (out,) = interpreter.get_input_details(), interpreter.get_output_details()
        DepthMetadata(
            model=self._checkpoint,
            input_size=self._size,
            output_size=int(out["shape"][1]),
            input_scale=float(inp["quantization"][0]),
            input_zero_point=int(inp["quantization"][1]),
            output_scale=float(out["quantization"][0]),
            output_zero_point=int(out["quantization"][1]),
            calibration_a=calibration[0],
            calibration_b=calibration[1],
        ).save(self.tflite_path.with_suffix(".json"))

    def validate(self):
        """Compare the int8 model with the fp32 ONNX on images."""
        session = make_cpu_session(str(self.onnx_path))
        model = Yolo26Depth.load(self.tflite_path)
        a, b = model.metadata.calibration_a, model.metadata.calibration_b
        correlations, within = [], []
        for path in self._calibration_images()[:N_VALIDATION_IMAGES]:
            image = self._load_image(path)
            x = image.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            ref = session.run(None, {session.get_inputs()[0].name: x})[0].squeeze()
            ref = a * np.clip(ref, *LOG_DEPTH_RANGE) + b
            out = np.log(model.run(image))
            correlations.append(float(np.corrcoef(ref.ravel(), out.ravel())[0, 1]))
            within.append(float((np.abs(ref - out) < np.log(1.25)).mean()))
        corr = float(np.mean(correlations))
        logger.info(
            "int8 vs fp32 on %d images: log-depth correlation %.4f, %.1f%% of pixels within 25%%",
            len(correlations), corr, 100 * float(np.mean(within)),
        )
        if not corr >= MIN_CORRELATION:
            raise ValueError(f"The int8 model diverges from fp32: correlation {corr:.4f} < {MIN_CORRELATION}")

    def export_torq(
        self, compile_flags: list[str] | None = None, *, compiler_path: str | os.PathLike | None = None,
        use_binary: bool = False, local_compile: bool = False,
    ):
        # Bytecode: the TOSA text format differs between compiler versions.
        mlir = self.tflite_path.with_suffix(".mlir")
        try:
            subprocess.run(
                ["tosa-converter-for-tflite", str(self.tflite_path), "--bytecode", "-o", str(mlir)],
                check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except FileNotFoundError:
            raise RuntimeError("tosa-converter-for-tflite not found in PATH (pip install tosa-converter-for-tflite)") from None
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"tosa-converter-for-tflite failed:\n{exc.stdout}") from None
        logger.info("Compiling '%s'...", mlir)
        compile_mlir_for_vm(
            mlir, self.vmfb_path, compiler_args=COMPILE_FLAGS + list(compile_flags or []),
            compiler_path=compiler_path, use_binary=use_binary or compiler_path is not None, local_compile=local_compile,
        )
        logger.info("Wrote '%s'", self.vmfb_path)

    def export(self):
        calibration = self.export_onnx()
        self.quantize()
        self.write_metadata(calibration)
        self.validate()


def export_yolo26_depth_from_args(args: argparse.Namespace):
    configure_logging(args.logging)
    exporter = Yolo26DepthExporter(
        args.size, args.model_size, weights=args.weights, calib_dir=args.calib_dir, models_dir=args.models_dir,
    )
    exporter.export()
    if not args.skip_torq:
        exporter.export_torq(
            args.compile_flags, compiler_path=args.compiler_path, use_binary=args.use_binary,
            local_compile=args.local_compile,
        )


def main():
    parser = argparse.ArgumentParser(description="Export YOLO26 depth to Torq")
    add_yolo26_depth_export_args(parser)
    export_yolo26_depth_from_args(parser.parse_args())


if __name__ == "__main__":
    main()
