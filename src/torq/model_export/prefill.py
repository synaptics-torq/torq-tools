# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""One symbolic decoder, specialized by the compiler for supported token counts."""

import argparse
import logging
import subprocess

import onnx
from onnx import numpy_helper

from ..utils.compile import _resolve_compiler


SEQUENCE_DIM = "sequence_length"
_NSS_BUDGET_FLAG = "--torq-max-nss-programs-size"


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


def set_batch_prefill(exporter, enabled, sizes):
    """Select one symbolic decoder and its explicit sizes (none: probe at compile time)."""
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("batch_prefill is boolean; use batch_prefill_sizes for token counts")
    exporter._symbolic_prefill = bool(enabled or sizes)
    exporter._batch_prefill_sizes = canonical_sizes(sizes) if sizes else ()
    if exporter._symbolic_prefill and not exporter._static_models:
        raise ValueError("batch prefill requires decoder conversion; remove --dynamic-models")
    if exporter._symbolic_prefill and getattr(exporter, "_split_model", False):
        raise ValueError("batch prefill uses one decoder; remove --split-model and use optional --split-lm-head")
    if exporter._batch_prefill_sizes and max(exporter._batch_prefill_sizes) > exporter._context_length:
        raise ValueError("batch sizes cannot exceed --context-length")


def configure_batch_prefill(exporter, args):
    """Resolve CLI defaults before any export directory is modified."""
    if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in getattr(args, "compile_flags", ()) or ()):
        raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
    enabled = getattr(args, "batch_prefill", False)
    exporter._probe_batch_prefill = enabled is True
    sizes = getattr(args, "batch_prefill_sizes", None)
    if enabled is False and sizes:
        raise ValueError("--no-batch-prefill conflicts with --batch-prefill-sizes")
    if enabled is None:
        enabled = bool(sizes) or not args.skip_torq
        if enabled and not exporter._static_models and not sizes:
            logging.getLogger(__name__).warning("Batch prefill is disabled for dynamic CPU exports")
            enabled = False
        if enabled and getattr(exporter, "_split_model", False) and not sizes:
            logging.getLogger(__name__).warning("Batch prefill is disabled for --split-model; use --split-lm-head for one symbolic decoder")
            enabled = False
    set_batch_prefill(exporter, enabled, sizes)
    if getattr(args, "view_graph_edits", False):
        return
    if enabled and not sizes and args.skip_torq:
        raise ValueError("automatic sizing requires compiler probing; provide --batch-prefill-sizes for ONNX-only export")
    if enabled and (not args.skip_torq or not sizes):
        try:
            check_batch_prefill_compiler(args.compiler_path)
        except ValueError as error:
            if getattr(args, "batch_prefill", None) is not None or sizes:
                raise
            logging.getLogger(__name__).warning("Batch prefill is disabled: %s", error)
            exporter._symbolic_prefill = False


def decoder_compile_flags(exporter, flags, component, compiler_path=None, user_flags=(), *, profile=None):
    if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in flags):
        raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
    if not exporter._symbolic_prefill:
        return flags
    target_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    target_parser.add_argument("--torq-hw", default="SL2610")
    chip = target_parser.parse_known_args(flags)[0].torq_hw
    if profile is None or chip.upper() != "SL2610":
        profile = {}
    nss_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    nss_parser.add_argument(_NSS_BUDGET_FLAG)
    user_budget = nss_parser.parse_known_args(user_flags)[0].torq_max_nss_programs_size
    common = profile.get("common", ())
    if common:
        _, flags = nss_parser.parse_known_args(flags)
        flags.extend(common if user_budget is None else [f"{_NSS_BUDGET_FLAG}={user_budget}"])
    if component not in ("model", "decoder_model_merged"):
        return flags
    check_batch_prefill_compiler(compiler_path)
    # Affected compiler builds need this to preserve the dynamic state outputs.
    binding_flag = "--iree-scheduling-optimize-bindings"
    binding_options = [flag for flag in flags if flag.split("=", 1)[0] == binding_flag]
    if any(option not in (f"{binding_flag}=false", f"{binding_flag}=0") for option in binding_options):
        raise ValueError("symbolic decoder outputs require --iree-scheduling-optimize-bindings=false with this compiler")
    if user_budget is None and not common:
        _, flags = nss_parser.parse_known_args(flags)
        if chip.upper() == "SL2610":
            # The compiler's default budget can run out when a decoder
            # contains several specializations of its dispatches.
            flags.append(f"{_NSS_BUDGET_FLAG}={32 * 1024 * 1024}")
    flags = [flag for flag in flags if flag.split("=", 1)[0] != binding_flag]
    flags.append(f"{binding_flag}=false")
    if not exporter._batch_prefill_sizes:
        preset = profile.get("decoder", ())
        if preset and not getattr(exporter, "_probe_batch_prefill", False):
            logging.getLogger(__name__).info("Using release batch-prefill flags: %s", " ".join(preset))
            return [*flags, *preset]
        # Probe with the flags the decoder is finally compiled with.
        from .prefill_sizes import recommend
        model_path = exporter._export_paths[component]
        logging.getLogger(__name__).info("Probing batch-prefill sizes for %s", model_path.name)
        report = recommend(model_path, context_length=exporter._context_length,
                           tool=_resolve_compiler(compiler_path), chip=chip, compiler_options=flags,
                           work_dir=exporter._models_dir / "prefill-probes", exclude_lm_head=True)
        if report is None or not report.chosen:
            raise ValueError("size probing found no supported sizes; provide --batch-prefill-sizes explicitly")
        exporter._batch_prefill_sizes = canonical_sizes(report.chosen)
    sizes = ",".join(map(str, exporter._batch_prefill_sizes))
    logging.getLogger(__name__).info("Compiling batch-prefill sizes %s", sizes)
    return [*flags, f"--torq-batch-sizes={sizes}"]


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
