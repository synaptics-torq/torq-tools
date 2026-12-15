# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
from typing import Final

from ...utils.compile import add_torq_args
from ...utils.logging import add_logging_args

STRIDE: Final[int] = 32
DEFAULT_SIZE: Final[int] = 448
MODEL_SIZES: Final[list[str]] = ["n", "s", "l"]
DEFAULT_MODELS_DIR: Final[str] = "models"


def image_size(value: str) -> int:
    size = int(value)
    if size <= 0 or size % STRIDE:
        raise argparse.ArgumentTypeError(f"{size} is not a positive multiple of the model stride, {STRIDE}")
    return size


def add_yolo26_depth_export_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--model-size",
        choices=MODEL_SIZES,
        default="n",
        help="YOLO26-depth checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "-s", "--size",
        type=image_size,
        default=DEFAULT_SIZE,
        metavar="PIXELS",
        help=(
            f"Square input size, a multiple of {STRIDE}; the depth map is a quarter of it "
            "(default: %(default)s; the weights were trained at 768)"
        ),
    )
    parser.add_argument(
        "--weights",
        type=str,
        metavar=".pt",
        help="Local Ultralytics checkpoint (default: download yolo26<size>-depth.pt)",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        metavar="DIR",
        help="Directory of calibration images for int8 quantization (default: download COCO128)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=DEFAULT_MODELS_DIR,
        metavar="DIR",
        help="Source and export base directory (default: %(default)s)",
    )
    add_logging_args(parser)
    add_torq_args(parser, skip=True)


def add_yolo26_depth_infer_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "inputs",
        type=str,
        nargs="+",
        help="Input images",
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        required=True,
        metavar=".tflite | .vmfb",
        help="Path to the exported model; its .json metadata file must be next to it",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=".",
        metavar="DIR",
        help="Where to write '<image>_depth.png' (16-bit, millimeters; default: current directory)",
    )
    parser.add_argument(
        "-j", "--threads",
        type=int,
        help="Number of cores to use for CPU execution (default: all)",
    )
    add_logging_args(parser)
