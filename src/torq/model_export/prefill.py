# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""One symbolic decoder, specialized by the compiler for supported token counts."""

import argparse
import json
import logging
import subprocess
from contextlib import contextmanager
from pathlib import Path

import onnx
from onnx import numpy_helper

from ..utils.compile import COMPILE_FLAGS_FILE, _resolve_compiler


SEQUENCE_DIM = "sequence_length"
# Chunk sizes ONNX validation runs a symbolic decoder with before the probe picks
# the compiled ones: the graph is the same for every S, so mixed chunks suffice.
VALIDATION_SIZES = (1, 3, 8)


def parse_prefill_sizes(value):
    try:
        sizes = canonical_sizes(int(s) for s in value.split(","))
        if sizes == (1,):
            raise ValueError("batch sizes need a prefill size above 1; use --no-batch-prefill for decode only")
        return sizes
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def canonical_sizes(sizes):
    sizes = tuple(sizes)
    if not sizes or any(type(s) is not int or s < 1 for s in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("batch sizes must be distinct positive integers")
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
    if exporter._batch_prefill_sizes and max(exporter._batch_prefill_sizes) > exporter._max_gen_tokens:
        raise ValueError("batch sizes cannot exceed --max-gen-tokens")


def configure_batch_prefill(exporter, args):
    """Resolve CLI defaults before any export directory is modified."""
    if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in getattr(args, "compile_flags", ()) or ()):
        raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
    enabled = getattr(args, "batch_prefill", False)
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


def decoder_compile_flags(exporter, flags, component, compiler_path=None, user_flags=()):
    if not exporter._symbolic_prefill or component not in ("model", "decoder_model_merged"):
        if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in flags):
            raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
        return flags
    check_batch_prefill_compiler(compiler_path)
    if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in flags):
        raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
    if any(flag in ("--iree-scheduling-optimize-bindings", "--iree-scheduling-optimize-bindings=true") for flag in flags):
        raise ValueError("symbolic decoder outputs require --iree-scheduling-optimize-bindings=false with this compiler")
    if not any(flag.split("=", 1)[0] == "--torq-max-nss-programs-size" for flag in user_flags):
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--torq-max-nss-programs-size")
        _, flags = parser.parse_known_args(flags)
    flags = [*flags, "--iree-scheduling-optimize-bindings=false"]
    if not exporter._batch_prefill_sizes:
        # Probe with the flags the decoder is finally compiled with.
        from .prefill_sizes import recommend
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--torq-hw", default="SL2610")
        chip = parser.parse_known_args(flags)[0].torq_hw
        report = recommend(exporter._export_paths[component], context_length=exporter._max_gen_tokens,
                           tool=_resolve_compiler(compiler_path), chip=chip, compiler_options=flags,
                           work_dir=exporter._models_dir / "prefill-probes")
        if report is None or not report.chosen:
            raise ValueError("size probing found no supported sizes; provide --batch-prefill-sizes explicitly")
        exporter._batch_prefill_sizes = canonical_sizes(report.chosen)
    write_batch_prefill_config(exporter)
    final = [*flags, "--torq-batch-sizes=" + ",".join(map(str, exporter._batch_prefill_sizes))]
    record_batch_prefill_flags(exporter, final)
    return final


@contextmanager
def validation_prefill_sizes(exporter):
    """Let the ONNX runners prefill a symbolic decoder whose sizes are not probed yet."""
    if not exporter._symbolic_prefill or exporter._batch_prefill_sizes:
        yield
        return
    configs = {Path(path).parent / "config.json" for path in exporter._export_paths.values()}
    saved = {path: path.read_text() if path.exists() else None for path in configs}
    exporter._batch_prefill_sizes = tuple(s for s in VALIDATION_SIZES if s <= exporter._max_gen_tokens)
    try:
        write_batch_prefill_config(exporter)
        yield
    finally:
        exporter._batch_prefill_sizes = ()
        for path, text in saved.items():
            if text is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(text)


def record_batch_prefill_flags(exporter, flags):
    """Record the final batch-prefill flags in each variant's compile_flags.json
    snapshot, so a standalone recompile from the export dir keeps them. The
    snapshot is a flat flag list shared by all components; --torq-batch-sizes is
    a no-op for static ones. Replaces any earlier batch-prefill entry so a rerun
    with different sizes cannot leave two --torq-batch-sizes flags."""
    names = ("--torq-batch-sizes", "--iree-scheduling-optimize-bindings")
    batch = list(dict.fromkeys(f for f in flags if f.split("=", 1)[0] in names))
    for root in {Path(path).parent for path in exporter._export_paths.values()}:
        path = root / COMPILE_FLAGS_FILE
        if not path.is_file():
            continue
        config = json.loads(path.read_text())
        recorded = [f for f in config.get("flags") or [] if f.split("=", 1)[0] not in names]
        config["flags"] = [*recorded, *batch]
        path.write_text(json.dumps(config, indent=2) + "\n")


def write_batch_prefill_config(exporter):
    if not exporter._symbolic_prefill or not exporter._batch_prefill_sizes:
        return
    for root in {Path(path).parent for path in exporter._export_paths.values()}:
        path = root / "config.json"
        config = json.loads(path.read_text()) if path.exists() else {}
        config["batch_prefill_sizes"] = list(exporter._batch_prefill_sizes)
        path.write_text(json.dumps(config, indent=2) + "\n")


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
