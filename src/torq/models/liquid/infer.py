# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import argparse
from pathlib import Path

from ...utils.onnx import llm_infer_token_limit

from . import add_liquid_infer_args
from ._inference import LiquidDynamic, LiquidStatic


def infer_liquid(args: argparse.Namespace):
    token_limit = llm_infer_token_limit(args)
    limit_arg = "max_new_tokens" if args.dynamic_model else "context_length"
    inputs = args.inputs
    model_args = {
        "model_path": args.model,
        "max_inp_len": args.max_inp_len,
        limit_arg: token_limit,
        "n_threads": args.threads,
        "instruct_model": args.instruct_model,
    }

    # If a local tokenizer / config lives next to the model, prefer it over HF
    model_parent = Path(args.model).resolve().parent
    for parent in (model_parent, *model_parent.parents):
        cfg = parent / "config.json"
        tok = parent / "tokenizer.json"
        if cfg.exists() and tok.exists():
            model_args["config_path"] = str(cfg)
            model_args["tokenizer_path"] = str(tok)
            break

    model_cls = LiquidDynamic if args.dynamic_model else LiquidStatic
    liquid = model_cls.from_onnx(**model_args)
    for inp in inputs:
        out = liquid.run(inp, token_limit)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LFM2.5 (Liquid) inference.")
    add_liquid_infer_args(parser)
    infer_liquid(parser.parse_args())
