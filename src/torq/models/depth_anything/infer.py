# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import logging
from pathlib import Path

import numpy as np

from . import add_depth_anything_infer_args
from ._inference import DepthAnything, preprocess
from ...utils.logging import configure_logging


def infer_depth_anything(args: argparse.Namespace):
    configure_logging(args.logging)
    logger = logging.getLogger("DepthAnything")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Depth Anything inference reads and writes images with Pillow: pip install pillow") from exc

    model = DepthAnything.load(args.model, args.size, n_threads=args.threads)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        image = Image.open(path).convert("RGB").resize((args.size, args.size), Image.BICUBIC)
        depth = model.run(preprocess(np.asarray(image)))
        lo, hi = float(depth.min()), float(depth.max())
        gray = ((depth - lo) / max(hi - lo, 1e-6) * 255.0).astype(np.uint8)
        out_path = out_dir / f"{Path(path).stem}_depth.png"
        Image.fromarray(gray).save(out_path)
        logger.info("%s -> %s (%.1f ms)", path, out_path, model.last_infer_time)
        print(f"{path}: depth {lo:.3f}..{hi:.3f} -> {out_path} ({model.last_infer_time:.1f} ms)")


def main():
    parser = argparse.ArgumentParser("Run Depth Anything inference")
    add_depth_anything_infer_args(parser)
    infer_depth_anything(parser.parse_args())


if __name__ == "__main__":
    main()
