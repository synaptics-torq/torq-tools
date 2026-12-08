# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import json
import logging
from types import SimpleNamespace

import pytest
from onnx import TensorProto, helper

from torq.model_export.prefill import (canonical_sizes, configure_batch_prefill, decoder_compile_flags, parse_prefill_sizes,
                                      validate_symbolic_decoder)


def model(**inputs):
    return helper.make_model(helper.make_graph([], "main", [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                                                              for name, shape in inputs.items()], []))


def test_contract_has_one_token_symbol_and_static_state():
    validate_symbolic_decoder(model(inputs_embeds=[1, "sequence_length", 8], position=[1], past_conv=[1, 8, 3]))
    for inputs in (dict(input_ids=[1, 1]), dict(input_ids=[1, "S"]),
                   dict(input_ids=[1, "sequence_length"], position=["sequence_length"]),
                   dict(input_ids=[1, "sequence_length"], attention_mask=[1, "other_length"])):
        with pytest.raises(ValueError):
            validate_symbolic_decoder(model(**inputs))


@pytest.mark.parametrize("sizes", [(), (0,), (-1,), (True,), (1, 1), (1, 2.5)])
def test_invalid_sizes_fail(sizes):
    with pytest.raises(ValueError):
        canonical_sizes(sizes)


def test_sizes_include_decode_and_sort():
    assert canonical_sizes((8, 3)) == (1, 3, 8)
    assert parse_prefill_sizes("8,3") == (1, 3, 8)
    for value in ("1", "1,0", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_prefill_sizes(value)


def test_contract_rejects_unknown_rank_input():
    decoder = model(input_ids=[1, "sequence_length"])
    decoder.graph.input.append(helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, None))
    with pytest.raises(ValueError, match="unknown rank"):
        validate_symbolic_decoder(decoder)


def test_decoder_flags_config_and_companion_scope(tmp_path, monkeypatch):
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    export = SimpleNamespace(_symbolic_prefill=True, _batch_prefill_sizes=(1, 3, 8),
                             _export_paths={"model": tmp_path / "transformer.onnx", "lm_head": tmp_path / "lm_head.onnx"})
    (tmp_path / "config.json").write_text('{"hidden_size": 8}')
    flags = decoder_compile_flags(export, ["--torq-convert-dtypes"], "model")
    assert "--torq-batch-sizes=1,3,8" in flags
    assert "--iree-scheduling-optimize-bindings=false" in flags
    assert not any(flag.startswith("--torq-max-nss-programs-size") for flag in flags)
    for inherited in (["--torq-max-nss-programs-size=12582912"], ["--torq-max-nss-programs-size", "12582912"]):
        assert decoder_compile_flags(export, [*inherited, "--torq-disable-slicing"], "model") == [
            "--torq-disable-slicing", "--iree-scheduling-optimize-bindings=false", "--torq-batch-sizes=1,3,8"]
    user_flags = ["--torq-max-nss-programs-size=40000000"]
    assert decoder_compile_flags(export, user_flags, "model", user_flags=user_flags).count(user_flags[0]) == 1
    assert json.loads((tmp_path / "config.json").read_text()) == {"hidden_size": 8, "batch_prefill_sizes": [1, 3, 8]}
    assert decoder_compile_flags(export, ["--torq-convert-dtypes"], "lm_head") == ["--torq-convert-dtypes"]
    for flags in (["--torq-batch-sizes=1,2"], ["--torq-batch-sizes", "1,2"], ["--iree-scheduling-optimize-bindings=true"]):
        with pytest.raises(ValueError):
            decoder_compile_flags(export, flags, "model")


def test_decoder_flags_recorded_in_compile_flags_snapshot(tmp_path, monkeypatch):
    """The snapshot a standalone recompile reads must carry the batch-prefill
    flags, and a rerun with different sizes replaces them instead of piling up."""
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    snapshot = tmp_path / "compile_flags.json"
    snapshot.write_text(json.dumps({"flags": ["--a"]}) + "\n")
    export = SimpleNamespace(_symbolic_prefill=True, _batch_prefill_sizes=(1, 3, 8),
                             _export_paths={"model": tmp_path / "transformer.onnx"})
    result = decoder_compile_flags(export, ["--a"], "model")
    assert result == ["--a", "--iree-scheduling-optimize-bindings=false", "--torq-batch-sizes=1,3,8"]
    assert json.loads(snapshot.read_text())["flags"] == result
    # Rerun with new sizes: one batch-sizes entry, and non-batch flags survive.
    export._batch_prefill_sizes = (1, 4)
    decoder_compile_flags(export, ["--a"], "model")
    recorded = json.loads(snapshot.read_text())["flags"]
    assert recorded == ["--a", "--iree-scheduling-optimize-bindings=false", "--torq-batch-sizes=1,4"]
    # A dir without a snapshot (no validated model flags) is left alone.
    other = tmp_path / "empty"
    other.mkdir()
    export._export_paths = {"model": other / "transformer.onnx"}
    decoder_compile_flags(export, ["--a"], "model")
    assert not (other / "compile_flags.json").exists()


def test_onnx_only_explicit_sizes_and_conflicts():
    export = SimpleNamespace(_static_models=True, _max_gen_tokens=16)
    args = SimpleNamespace(batch_prefill=None, batch_prefill_sizes=(1, 8), skip_torq=True, compiler_path=None)
    configure_batch_prefill(export, args)
    assert export._symbolic_prefill
    assert export._batch_prefill_sizes == (1, 8)
    args.batch_prefill = False
    with pytest.raises(ValueError, match="conflicts"):
        configure_batch_prefill(export, args)
    args.batch_prefill_sizes = None
    configure_batch_prefill(export, args)
    assert not export._symbolic_prefill
    args.batch_prefill = True
    with pytest.raises(ValueError):
        configure_batch_prefill(export, args)


def test_split_decoder_default_falls_back_but_explicit_request_fails(caplog):
    export = SimpleNamespace(_static_models=True, _split_model=True, _max_gen_tokens=16)
    args = SimpleNamespace(batch_prefill=None, batch_prefill_sizes=None, skip_torq=False, compiler_path=None)
    configure_batch_prefill(export, args)
    assert not export._symbolic_prefill
    assert "disabled for --split-model" in caplog.text
    args.batch_prefill = True
    with pytest.raises(ValueError, match="one decoder"):
        configure_batch_prefill(export, args)


def test_unsupported_compiler_default_falls_back_but_explicit_request_fails(tmp_path, caplog):
    export = SimpleNamespace(_static_models=True, _max_gen_tokens=16)
    for compiler in (tmp_path / "missing", "true"):  # not runnable; runs without the flag
        args = SimpleNamespace(batch_prefill=None, batch_prefill_sizes=None, skip_torq=False, compiler_path=compiler)
        configure_batch_prefill(export, args)
        assert not export._symbolic_prefill
        args.batch_prefill = True
        with pytest.raises(ValueError, match="--torq-batch-sizes"):
            configure_batch_prefill(export, args)
    assert "Batch prefill is disabled" in caplog.text


def test_automatic_probe_uses_final_path_target_and_flags(tmp_path, monkeypatch):
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    monkeypatch.setattr("torq.model_export.prefill._resolve_compiler", lambda _: "compiler")
    calls = []

    def recommend(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(chosen=(3, 8))

    monkeypatch.setattr("torq.model_export.prefill_sizes.recommend", recommend)
    path = tmp_path / "converted.onnx"
    export = SimpleNamespace(_symbolic_prefill=True, _batch_prefill_sizes=(), _max_gen_tokens=16,
                             _models_dir=tmp_path, _export_paths={"model": path})
    flags = ["--torq-hw=SR200", "--torq-max-nss-programs-size=12582912", "--torq-convert-dtypes"]
    result = decoder_compile_flags(export, flags, "model")
    assert calls[0][0] == path
    assert calls[0][1]["chip"] == "SR200"
    # The probe sees the final decoder flags, minus only the chosen sizes.
    assert calls[0][1]["compiler_options"] == result[:-1]
    assert result[-1] == "--torq-batch-sizes=1,3,8"
    assert not any(flag.startswith("--torq-max-nss-programs-size") for flag in result)


def test_qwen_quantized_stage_keeps_an_fp32_graph(tmp_path):
    pytest.importorskip("torq.lab.quantization.onnx.weights")
    import numpy as np
    import onnx
    import onnxruntime as ort
    from torq.lab.quantization.onnx.weights import QuantizationConfig
    from torq.model_export.onnx import DQLWeightQuantizer

    rng = np.random.default_rng(0)
    # Every block spans zero, like real weights: the int4 zero point cannot offset one that does not.
    values = np.abs(rng.normal(size=(8, 8))).astype(np.float32)
    values[::2] *= -1
    weights = onnx.numpy_helper.from_array(values, "weights")
    graph = helper.make_graph([helper.make_node("MatMul", ["x", "weights"], ["y"], name="projection")], "main",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "sequence_length", 8])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, "sequence_length", 8])], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    reference = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    quantizer = DQLWeightQuantizer(path, tmp_path / "quantized.onnx")
    quantized = onnx.ModelProto()
    quantized.CopyFrom(model)
    info = quantizer._find_matmul_weights(quantized)
    quantizer._quantize_to_dql(quantized, info, QuantizationConfig.uniform(bits=4, block_size=4))
    # The quantizer's BF16 scales are promoted, so the stage stays a valid FP32
    # graph that runs before (and without) dtype conversion.
    assert any(node.op_type == "DequantizeLinear" for node in quantized.graph.node)
    assert all(tensor.data_type != TensorProto.BFLOAT16 for tensor in quantized.graph.initializer)
    session = ort.InferenceSession(quantized.SerializeToString(), providers=["CPUExecutionProvider"])
    for size in (1, 3, 8):
        x = rng.normal(size=(1, size, 8)).astype(np.float32)
        expected = reference.run(None, {"x": x})[0]
        np.testing.assert_allclose(session.run(None, {"x": x})[0], expected, atol=0.1 * np.abs(expected).max())


@pytest.mark.parametrize("vl", [False, True])
def test_liquid_shape_propagation_retains_symbolic_slice_axes(vl):
    from support.dynamic_prefill import short_conv
    from torq.models.liquid.export import LiquidModelExporter
    from torq.models.liquid.export_vl import LiquidVLModelExporter

    cls = LiquidVLModelExporter if vl else LiquidModelExporter
    exporter = object.__new__(cls)
    exporter._logger = logging.getLogger("test")
    exporter._symbolic_prefill = True
    model = short_conv(shifted=True)
    name = next(v.name for v in model.graph.value_info if "/shifted/rows0" in v.name)
    output = exporter._propagate_static_shapes(model)
    value = next(v for v in output.graph.value_info if v.name == name)
    assert [d.dim_value for d in value.type.tensor_type.shape.dim[:2]] == [1, 4]
    checked = exporter.check_model(output)
    value = next(v for v in checked.graph.value_info if v.name == name)
    assert [d.dim_value for d in value.type.tensor_type.shape.dim[:2]] == [1, 4]


@pytest.mark.parametrize("squeeze", [False, True])
@pytest.mark.parametrize("dtype", [TensorProto.INT32, TensorProto.INT64])
def test_liquid_static_positions_preserve_source_integer_type(tmp_path, squeeze, dtype):
    import numpy as np
    import onnx
    from torq.models.liquid.export import LiquidModelExporter
    from torq.utils.ort import make_cpu_session

    nodes = [helper.make_node("Squeeze", ["length", "axes"], ["scalar"])] if squeeze else []
    nodes += [helper.make_node("Reshape", ["scalar" if squeeze else "length", "shape"], ["start"]),
              helper.make_node("Add", ["start", "offsets"], ["positions"])]
    graph = helper.make_graph(nodes, "positions", [helper.make_tensor_value_info("length", dtype, [1])],
                              [helper.make_tensor_value_info("positions", dtype, [1, 3])],
                              [helper.make_tensor("axes", TensorProto.INT64, [1], [0]),
                               helper.make_tensor("shape", TensorProto.INT64, [2], [1, 1]),
                               helper.make_tensor("offsets", dtype, [1, 3], [0, 1, 2])])
    source = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    source.ir_version = 10
    exporter = SimpleNamespace(_max_gen_tokens=256, _onnx_export_dtype=TensorProto.FLOAT,
                               _gqa_seqlen_inputs={"length"}, _harness=None,
                               _export_path_for_component=lambda _: tmp_path / "model.onnx",
                               _editor_dump_kwargs=lambda _: {},
                               graph_edit_blocks=lambda: {"model.static": [], "model.static (KV cache)": []})
    output = LiquidModelExporter._make_model_static(exporter, source, chunk_len=None)
    onnx.checker.check_model(output, full_check=True)
    session = make_cpu_session(output.SerializeToString())
    actual = session.run(None, {"position_ids": np.array([[71]], np.int64)})[0]
    np.testing.assert_array_equal(actual, [[71, 72, 73]])
    assert actual.dtype == onnx.helper.tensor_dtype_to_np_dtype(dtype)


def test_validation_prefills_symbolic_decoder_before_probing(tmp_path):
    from support.model_export import StubExporter

    exporter = StubExporter(tmp_path, {"model": model(input_ids=[1, "sequence_length"])})
    exporter._symbolic_prefill, exporter._batch_prefill_sizes, exporter._max_gen_tokens = True, (), 4
    seen = []
    exporter.validate_onnx = lambda: seen.append(json.loads((tmp_path / "export" / "config.json").read_text()))
    exporter.export_onnx(cleanup=False)
    assert seen == [{"batch_prefill_sizes": [1, 3]}]  # capped by the context
    assert not (tmp_path / "export" / "config.json").exists()
    assert exporter._batch_prefill_sizes == ()  # still probed at compile time


def test_liquid_vl_dynamic_quantization_keeps_image_prefill_unquantized(monkeypatch):
    from torq.models.liquid.export import LiquidModelExporter
    from torq.models.liquid.export_vl import DECODER, VISION, LiquidVLModelExporter

    parts = ["decoder_image_2part_A", "decoder_image_2part_B"]
    exporter = object.__new__(LiquidVLModelExporter)
    exporter._compile_vision = False
    exporter._vision_res = 128
    exporter._logger = logging.getLogger(__name__)
    exporter._export_paths = dict.fromkeys([DECODER, VISION, "vision_encoder_128", "lm_head", *parts])
    monkeypatch.setattr(LiquidModelExporter, "dynamic_quantize_models", lambda self, **kwargs: kwargs["skip"])

    assert exporter.dynamic_quantize_models(skip=["lm_head"]) == ["lm_head", VISION, *parts]
