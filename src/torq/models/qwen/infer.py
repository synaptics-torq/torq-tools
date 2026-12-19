import argparse

from ...utils.onnx import llm_infer_token_limit

from . import add_qwen_infer_args
from ._inference import QwenDynamic, QwenStatic


def infer_qwen(args: argparse.Namespace):
    token_limit = llm_infer_token_limit(args)
    model_cls = QwenDynamic if args.dynamic_model else QwenStatic
    limit_arg = "max_new_tokens" if args.dynamic_model else "context_length"
    qwen = model_cls.from_onnx(
        args.model,
        max_inp_len=args.max_inp_len,
        n_threads=args.threads,
        **{limit_arg: token_limit},
    )
    for inp in args.inputs:
        print(qwen.run(inp, token_limit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Qwen inference.")
    add_qwen_infer_args(parser)
    args = parser.parse_args()
    infer_qwen(args)
