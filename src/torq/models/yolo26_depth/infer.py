# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from . import add_yolo26_depth_infer_args
from ._inference import Yolo26Depth, load_image
from ...utils.logging import configure_logging


def infer_yolo26_depth(args: argparse.Namespace):
    configure_logging(args.logging)
    logger = logging.getLogger("YOLO26-depth")
    model = Yolo26Depth.load(args.model, n_threads=args.threads)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        image, original_size = load_image(path, model.size)
        depth = model.run(image)
        full = cv2.resize(depth, original_size, interpolation=cv2.INTER_LINEAR)
        out_path = out_dir / f"{Path(path).stem}_depth.png"
        cv2.imwrite(str(out_path), np.clip(np.round(full * 1000), 0, 65535).astype(np.uint16))
        logger.info("%s -> %s (%.1f ms)", path, out_path, model.last_infer_time)
        print(f"{path}: {depth.min():.2f}..{depth.max():.2f} m -> {out_path} ({model.last_infer_time:.1f} ms)")


def main():
    parser = argparse.ArgumentParser("Run YOLO26 depth inference")
    add_yolo26_depth_infer_args(parser)
    infer_yolo26_depth(parser.parse_args())


if __name__ == "__main__":
    main()
