import argparse

from ...utils.onnx import llm_infer_token_limit

from . import add_gemma3_infer_args
from ._inference import Gemma3Dynamic, Gemma3Static


def infer_gemma3(args: argparse.Namespace):
    token_limit = llm_infer_token_limit(args)
    inputs = args.inputs
    model_args = {
        "model_path": args.model,
        "max_inp_len": args.max_inp_len,
        "n_threads": args.threads,
        "instruct_model": args.instruct_model,
    }
    if not args.dynamic_model:
        model_args["context_length"] = token_limit
        model_cls = Gemma3Static
    else:
        model_cls = Gemma3Dynamic

    gemma = model_cls.from_onnx(**model_args)
    for inp in inputs:
        out = gemma.run(inp, token_limit)
        print(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Gemma3 inference.")
    add_gemma3_infer_args(parser)
    infer_gemma3(parser.parse_args())
