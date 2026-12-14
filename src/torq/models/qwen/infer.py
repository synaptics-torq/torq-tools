import argparse

from . import add_qwen_infer_args
from ._inference import QwenDynamic, QwenStatic


def infer_qwen(args: argparse.Namespace):
    if not args.dynamic_model and not args.max_gen_tokens:
        raise ValueError("--max-gen-tokens is required for static models")
    model_cls = QwenDynamic if args.dynamic_model else QwenStatic
    qwen = model_cls.from_onnx(
        args.model,
        max_inp_len=args.max_inp_len,
        max_gen_tokens=args.max_gen_tokens,
        n_threads=args.threads,
    )
    for inp in args.inputs:
        print(qwen.run(inp, args.max_gen_tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Qwen inference.")
    add_qwen_infer_args(parser)
    args = parser.parse_args()
    infer_qwen(args)
