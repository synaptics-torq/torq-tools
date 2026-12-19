# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Derived compile flags preserve user overrides and stage runtime assets."""

import sys

import ml_dtypes
import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest

import torq.model_export.onnx as me
from torq.utils import compile as tc
from support.model_export import StubDecoderExporter, StubExporter

pytestmark = pytest.mark.unit


def _tiny_model(*, symbolic=False) -> onnx.ModelProto:
    shape = [1, "sequence_length", 2] if symbolic else [2]
    inp = gs.Variable("inputs_embeds" if symbolic else "x", dtype=np.float32, shape=shape)
    out = gs.Variable("y", dtype=np.float32, shape=shape)
    graph = gs.Graph(
        nodes=[gs.Node("Identity", "id", inputs=[inp], outputs=[out])],
        inputs=[inp],
        outputs=[out],
        opset=17,
    )
    return gs.export_onnx(graph)


def _fake_compile(monkeypatch) -> list:
    calls = []

    def fake_export_torq(input_model, output_dir, **kwargs):
        calls.append(kwargs.get("compiler_args"))

    monkeypatch.setattr(me, "export_torq", fake_export_torq)
    return calls


def _exporter(tmp_path, extra_flags=()):
    exporter = StubExporter(tmp_path, {"model": _tiny_model()})
    exporter.export_onnx(validate=False, cleanup=False)
    exporter._auto_torq_compile_extras = lambda: list(extra_flags)
    return exporter


def test_run_options_add_nss_programs_size_flag(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    _exporter(tmp_path, ["--torq-max-nss-programs-size", "402653184"]).export_torq()

    assert calls == [["--torq-max-nss-programs-size", "402653184"]]


def test_compile_receives_inferred_intermediate_shapes(tmp_path, monkeypatch):
    exporter = _exporter(tmp_path)
    graph = _tiny_model().graph
    graph.node[0].output[0] = "intermediate"
    graph.node.append(onnx.helper.make_node("Relu", ["intermediate"], ["y"]))
    path = exporter._export_paths["model"]
    onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)]), path)

    def compile_checked_model(input_model, output_dir, **kwargs):
        model = onnx.load(input_model)
        intermediate = next(v for v in model.graph.value_info if v.name == "intermediate")
        assert intermediate.type.tensor_type.shape.dim[0].dim_value == 2

    monkeypatch.setattr(me, "export_torq", compile_checked_model)
    exporter.export_torq()


def test_existing_nss_flag_is_not_duplicated(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    _exporter(tmp_path, ["--torq-max-nss-programs-size", "402653184"]).export_torq(
        torq_compile_args=["--torq-max-nss-programs-size", "999"]
    )

    assert calls == [["--torq-max-nss-programs-size", "999"]]


def test_encoder_export_keeps_generic_component_behavior(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    exporter = StubExporter(tmp_path, {"model": _tiny_model()}, static_models=True)
    exporter.export_onnx(validate=False, cleanup=False)
    exporter.export_torq(torq_compile_args=["--user"])
    assert calls == [["--user"]]
    assert not hasattr(exporter, "_decoder_component")
    assert not hasattr(exporter, "configure_batch_prefill")


def test_symbolic_decoder_does_not_exempt_encoder(tmp_path, monkeypatch):
    components = {"decoder": _tiny_model(symbolic=True), "encoder": _tiny_model(symbolic=True)}
    exporter = StubDecoderExporter(
        tmp_path, components, decoder_component="decoder", batch_prefill=True,
        opt_configs=dict.fromkeys(components, me.ORTOptimizerConfig(1, 2)),
    )
    optimized = []
    monkeypatch.setattr(exporter, "optimize_model", lambda path, config: optimized.append(path.stem))
    with pytest.raises(ValueError, match="encoder.*dynamic shapes"):
        exporter.export_onnx(validate=False, cleanup=False)
    assert optimized == ["encoder"]


@pytest.mark.parametrize("decoder", [True, False])
def test_only_decoder_exports_rename_trimmed_heads(tmp_path, decoder):
    exporter = (StubDecoderExporter if decoder else StubExporter)(tmp_path, {})
    exporter._prepare()
    exporter._torq_dir.mkdir(parents=True)
    head = exporter._torq_dir / "lm_head.vmfb"
    head.touch()
    (exporter._torq_dir / "token_id_lut.npy").touch()
    exporter._stage_compiled_assets(set(), [])
    assert head.exists() != decoder
    assert head.with_suffix(".vmfb.trim").exists() == decoder


def test_symbolic_decoder_replaces_run_derived_nss_budget(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    exporter = StubDecoderExporter(tmp_path, {"model": _tiny_model(symbolic=True)}, batch_prefill_sizes=(1, 4))
    exporter.export_onnx(validate=False, cleanup=False)
    exporter._auto_torq_compile_extras = lambda: ["--torq-max-nss-programs-size", "402653184"]
    exporter.export_torq()

    assert calls == [[
        "--torq-max-nss-programs-size=33554432", "--iree-scheduling-optimize-bindings=false",
        "--torq-batch-sizes=1,4",
    ]]


def test_standalone_recompile_reuses_exact_component_flags(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    exporter = StubDecoderExporter(
        tmp_path, {"model": _tiny_model(symbolic=True), "lm_head": _tiny_model()}, batch_prefill_sizes=(1, 4)
    )
    exporter.export_onnx(validate=False, cleanup=False)
    exporter.export_torq(torq_compile_args=["--torq-disable-slicing"])
    pipeline_flags = calls.copy()
    calls.clear()
    monkeypatch.setattr(tc, "export_onnx_to_mlir", lambda *args, **kwargs: None)
    monkeypatch.setattr(tc, "compile_mlir_for_vm", lambda *args: calls.append(args[3]))
    for path in exporter._export_paths.values():
        monkeypatch.setattr(sys, "argv", ["compile", str(path)])
        tc.main()
    assert calls == pipeline_flags
    assert "--torq-batch-sizes=1,4" in calls[0]
    assert calls[1] == ["--torq-disable-slicing"]


def test_partial_recompile_keeps_skipped_component_flags(tmp_path, monkeypatch):
    _fake_compile(monkeypatch)
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    exporter = StubDecoderExporter(
        tmp_path, {"model": _tiny_model(symbolic=True), "lm_head": _tiny_model()}, batch_prefill_sizes=(1, 4)
    )
    exporter.export_onnx(validate=False, cleanup=False)
    exporter.export_torq()
    exporter.export_torq(skip=["model"])
    root = exporter._export_paths["model"].parent
    components = tc.read_compile_flags_file(root / tc.COMPILE_FLAGS_FILE)["components"]
    assert "--torq-batch-sizes=1,4" in components[exporter._export_paths["model"].stem]


def test_convert_io_flag_stages_runtime_dtype_artefacts(tmp_path, monkeypatch):
    _fake_compile(monkeypatch)
    exporter = _exporter(tmp_path)
    lut = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.save(exporter.export_dir / "token_embeddings.npy", lut)
    np.save(exporter.export_dir / "pos_ids.npy", np.arange(4, dtype=np.int64))

    exporter.export_torq(torq_compile_args=["--torq-convert-dtypes", "--torq-convert-io-dtype"])

    compiled = exporter.export_dir / "compiled"
    expected = tmp_path / "expected.npy"
    np.save(expected, lut.astype(ml_dtypes.bfloat16))
    assert (compiled / "token_embeddings.npy").read_bytes() == expected.read_bytes()
    assert np.load(compiled / "pos_ids.npy").dtype == np.int32
    assert np.load(exporter.export_dir / "token_embeddings.npy").dtype == np.float32
    assert np.load(exporter.export_dir / "pos_ids.npy").dtype == np.int64


@pytest.mark.parametrize(
    "flags",
    [
        ["--torq-convert-dtypes"],
        ["--torq-convert-io-dtype"],
        ["--torq-convert-dtypes", "--torq-convert-io-dtype", "--torq-convert-dtypes=false"],
    ],
)
def test_artefact_staging_preserves_dtype_unless_both_convert_flags_are_on(
    tmp_path, monkeypatch, flags
):
    """The vmfb I/O stays fp32 unless --torq-convert-dtypes runs with
    --torq-convert-io-dtype, so runtime tables are staged without dtype conversion."""
    _fake_compile(monkeypatch)
    exporter = _exporter(tmp_path)
    np.save(exporter.export_dir / "token_embeddings.npy", np.zeros((2, 4), dtype=np.float32))

    exporter.export_torq(torq_compile_args=flags)

    staged = np.load(exporter.export_dir / "compiled" / "token_embeddings.npy")
    assert staged.dtype == np.float32
    np.testing.assert_array_equal(staged, np.zeros((2, 4), dtype=np.float32))
