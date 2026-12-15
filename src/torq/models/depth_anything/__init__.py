# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
from typing import Final

from ...utils.compile import add_torq_args
from ...utils.logging import add_logging_args
from ...utils.onnx import add_onnx_args
from ...graph_edit.harness import add_graph_edit_harness_args


DEFAULT_HF_REPO: Final[str] = "onnx-community/depth-anything-v2-small"
PATCH_SIZE: Final[int] = 14
DEFAULT_SIZE: Final[int] = 196
VARIANTS: Final[list[str]] = ["fastest", "fast", "exact"]
DEFAULT_VARIANT: Final[str] = "fastest"
IMAGE_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGE_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


def image_size(value: str) -> int:
    size = int(value)
    if size <= 0 or size % PATCH_SIZE:
        raise argparse.ArgumentTypeError(
            f"{size} is not a positive multiple of the {PATCH_SIZE}-pixel patch size "
            f"(nearest: {max(PATCH_SIZE, round(size / PATCH_SIZE) * PATCH_SIZE)})"
        )
    return size


def add_depth_anything_export_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-s", "--size",
        type=image_size,
        default=DEFAULT_SIZE,
        metavar="PIXELS",
        help=f"Square input and output size, a multiple of {PATCH_SIZE} (default: %(default)s; the model's native size is 518)",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=DEFAULT_VARIANT,
        help=(
            "exact: the source graph; fast: GELU in its tanh form (Erf is slow on NSS); fastest: fast + the two "
            "output convolutions run before the final upsample instead of after it (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        metavar="REPO",
        help="Hugging Face repository with the dynamically quantized 'onnx/model_int8.onnx' (default: %(default)s)",
    )
    add_onnx_args(parser, dynamic_quantize=False, allow_no_opt=False)
    add_graph_edit_harness_args(parser)
    add_logging_args(parser)
    add_torq_args(parser, skip=True)


def add_depth_anything_infer_args(parser: argparse.ArgumentParser):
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
        metavar=".onnx | .vmfb",
        help="Path to the exported Depth Anything model",
    )
    parser.add_argument(
        "-s", "--size",
        type=image_size,
        default=DEFAULT_SIZE,
        metavar="PIXELS",
        help="Input size the model was exported with (default: %(default)s)",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=".",
        metavar="DIR",
        help="Where to write '<image>_depth.png' (default: current directory)",
    )
    parser.add_argument(
        "-j", "--threads",
        type=int,
        help="Number of cores to use for CPU execution (default: all)",
    )
    add_logging_args(parser)
