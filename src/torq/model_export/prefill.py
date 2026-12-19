# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""One symbolic decoder, specialized by the compiler for supported token counts."""

import argparse
import subprocess

import onnx
from onnx import numpy_helper

from ..utils.compile import _resolve_compiler


SEQUENCE_DIM = "sequence_length"


def parse_prefill_sizes(value):
    try:
        return canonical_sizes(int(s) for s in value.split(","))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def canonical_sizes(sizes):
    sizes = tuple(sizes)
    if not sizes or any(type(s) is not int or s < 1 for s in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("batch sizes must be distinct positive integers")
    if sizes == (1,):
        raise ValueError("batch sizes need a prefill size above 1; use --no-batch-prefill for decode only")
    return tuple(sorted({1, *sizes}))


def check_batch_prefill_compiler(compiler_path=None):
    compiler = _resolve_compiler(compiler_path)
    try:
        result = subprocess.run([compiler, "--help"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"cannot run {compiler} to check --torq-batch-sizes support: {error}") from error
    if "--torq-batch-sizes" not in result.stdout:
        raise ValueError(f"{compiler} does not support --torq-batch-sizes; install a supported compiler wheel")


def validate_symbolic_decoder(model):
    """Validate the input ABI; compiler execution additionally proves derived extents."""
    weights = {tensor.name for tensor in model.graph.initializer}
    found = False
    for inp in model.graph.input:
        if inp.name in weights:
            raise ValueError(f"weight '{inp.name}' must be an initializer, not a runtime input")
        if not inp.type.tensor_type.HasField("shape"):
            raise ValueError(f"input '{inp.name}' has an unknown rank")
        dims = inp.type.tensor_type.shape.dim
        if not dims:
            continue  # scalar
        dynamic = [i for i, dim in enumerate(dims) if not dim.HasField("dim_value")]
        if dynamic:
            if inp.name not in ("input_ids", "token_embedding", "inputs_embeds", "attention_mask"):
                raise ValueError(f"input '{inp.name}' must have a static shape")
            if any(dims[i].dim_param != SEQUENCE_DIM for i in dynamic):
                raise ValueError(f"input '{inp.name}' has an independent dynamic dimension")
            if inp.name != "attention_mask":
                if dynamic != [1] or dims[0].dim_value != 1:
                    raise ValueError(f"input '{inp.name}' must have shape [1, S, ...]")
                found = True
        if any(dim.HasField("dim_value") and dim.dim_value < 1 for dim in dims):
            raise ValueError(f"input '{inp.name}' has an invalid static dimension")
    if not found:
        raise ValueError("decoder needs a token or embedding input sized by sequence_length")


def _tensor_context_cache():
    """Importer support for packed integers and 16-bit float projection literals."""
    from iree.compiler import ir
    from iree.compiler.extras import onnx_importer

    class TensorContextCache(onnx_importer.ContextCache):
        def tensor_proto_to_attr(self, tensor):
            if tensor.data_type in (onnx.TensorProto.INT4, onnx.TensorProto.UINT4):
                values = numpy_helper.to_array(tensor).astype("uint8") & 15
                return ir.DenseResourceElementsAttr.get_from_buffer(
                    values, self._sanitize_name(tensor.name), self.tensor_proto_to_builtin_type(tensor), alignment=8)
            if tensor.data_type in (onnx.TensorProto.BFLOAT16, onnx.TensorProto.FLOAT16) and not tensor.HasField("raw_data"):
                return ir.DenseElementsAttr.get(numpy_helper.to_array(tensor).view("uint16"),
                                               type=self.tensor_proto_to_builtin_type(tensor))
            return super().tensor_proto_to_attr(tensor)

    return TensorContextCache
