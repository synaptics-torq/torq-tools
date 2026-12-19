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


@pytest.mark.parametrize("sizes", [(), (0,), (-1,), (True,), (1,), (1, 1), (1, 2.5)])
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
    export = SimpleNamespace(_decoder_component="model", _symbolic_prefill=True, _batch_prefill_sizes=(1, 3, 8),
                             _export_paths={"model": tmp_path / "transformer.onnx", "lm_head": tmp_path / "lm_head.onnx"})
    (tmp_path / "config.json").write_text('{"hidden_size": 8}')
    flags = decoder_compile_flags(export, ["--torq-convert-dtypes"], "model")
    assert "--torq-batch-sizes=1,3,8" in flags
    assert "--iree-scheduling-optimize-bindings=false" in flags
    nss_budget = "--torq-max-nss-programs-size=33554432"
    assert nss_budget in flags
    for inherited in (["--torq-max-nss-programs-size=1048576"], ["--torq-max-nss-programs-size", "1048576"]):
        assert decoder_compile_flags(export, [*inherited, "--torq-disable-slicing"], "model") == [
            "--torq-disable-slicing", nss_budget, "--iree-scheduling-optimize-bindings=false", "--torq-batch-sizes=1,3,8"]
    user_flags = ["--torq-max-nss-programs-size=40000000"]
    assert decoder_compile_flags(export, user_flags, "model", user_flags=user_flags).count(user_flags[0]) == 1
    assert json.loads((tmp_path / "config.json").read_text()) == {"hidden_size": 8}
    assert decoder_compile_flags(export, ["--torq-convert-dtypes"], "lm_head") == ["--torq-convert-dtypes"]
    binding_flag = "--iree-scheduling-optimize-bindings"
    for flags in (["--torq-batch-sizes=1,2"], ["--torq-batch-sizes", "1,2"], [f"{binding_flag}=true"], [f"{binding_flag}=1"]):
        with pytest.raises(ValueError):
            decoder_compile_flags(export, flags, "model")
    assert decoder_compile_flags(export, [f"{binding_flag}=0"], "model") == [
        nss_budget, f"{binding_flag}=false", "--torq-batch-sizes=1,3,8",
    ]


def test_no_batch_prefill_skips_compiler_check():
    export = SimpleNamespace(_decoder_component="model", _static_models=True)
    configure_batch_prefill(export, SimpleNamespace(batch_prefill=False, batch_prefill_sizes=None, skip_torq=False))
    assert not export._symbolic_prefill


def test_onnx_only_requires_explicit_sizes_for_batch_prefill():
    export = SimpleNamespace(_decoder_component="model", _static_models=True, _context_length=16)
    args = SimpleNamespace(batch_prefill=True, batch_prefill_sizes=None, skip_torq=True)
    configure_batch_prefill(export, args)
    assert not export._symbolic_prefill
    args.batch_prefill_sizes = (1, 8)
    configure_batch_prefill(export, args)
    assert export._symbolic_prefill
    assert export._batch_prefill_sizes == (1, 8)


@pytest.mark.parametrize("static, split, error", [(True, True, "one decoder"), (False, False, "decoder conversion")])
def test_incompatible_exports_reject_explicit_sizes(static, split, error):
    export = SimpleNamespace(_static_models=static, _decoder_component=None if split else "model", _context_length=16)
    args = SimpleNamespace(batch_prefill=True, batch_prefill_sizes=None, skip_torq=False)
    configure_batch_prefill(export, args)
    assert not export._symbolic_prefill
    args.batch_prefill_sizes = (1, 8)
    with pytest.raises(ValueError, match=error):
        configure_batch_prefill(export, args)


def test_unsupported_compiler_default_falls_back_but_explicit_request_fails(tmp_path, caplog):
    export = SimpleNamespace(_decoder_component="model", _static_models=True, _context_length=16)
    for compiler in (tmp_path / "missing", "true"):  # not runnable; runs without the flag
        args = SimpleNamespace(batch_prefill=True, batch_prefill_sizes=None, skip_torq=False, compiler_path=compiler)
        configure_batch_prefill(export, args)
        assert not export._symbolic_prefill
        args.batch_prefill_sizes = (1, 8)
        with pytest.raises(ValueError, match="--torq-batch-sizes"):
            configure_batch_prefill(export, args)
    assert "Batch prefill is disabled" in caplog.text


def test_automatic_probe_uses_final_path_target_and_flags(tmp_path, monkeypatch):
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    monkeypatch.setattr("torq.model_export.prefill._resolve_compiler", lambda _: "compiler")
    calls = []

    def recommend(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(chosen=(3, 8) if kwargs["chip"] == "SR200" else (4,))

    monkeypatch.setattr("torq.model_export.prefill_sizes.recommend", recommend)
    path = tmp_path / "converted.onnx"
    export = SimpleNamespace(_decoder_component="model", _static_models=True, _context_length=16,
                             _models_dir=tmp_path, _export_paths={"model": path})
    configure_batch_prefill(export, SimpleNamespace(batch_prefill=True, batch_prefill_sizes=None, skip_torq=False, compiler_path=None))
    flags = ["--torq-hw=SR200", "--torq-max-nss-programs-size=12582912", "--torq-convert-dtypes"]
    result = decoder_compile_flags(export, flags, "model")
    assert calls[0][0] == path
    assert calls[0][1]["chip"] == "SR200"
    assert calls[0][1]["exclude_lm_head"]
    # The probe sees the final decoder flags, minus only the chosen sizes.
    assert calls[0][1]["compiler_options"] == result[:-1]
    assert result[-1] == "--torq-batch-sizes=1,3,8"
    assert not any(flag.startswith("--torq-max-nss-programs-size") for flag in result)
    assert decoder_compile_flags(export, ["--torq-hw=SL2610"], "model")[-1] == "--torq-batch-sizes=1,4"
    assert export._batch_prefill_sizes == ()


def test_release_profile_applies_budget_and_only_defaults_decoder_sizes(monkeypatch):
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    export = SimpleNamespace(_decoder_component="model", _static_models=True, _context_length=2048)
    args = SimpleNamespace(batch_prefill=True, batch_prefill_sizes=None, skip_torq=False, compiler_path=None)
    configure_batch_prefill(export, args)
    budget = "--torq-max-nss-programs-size=402653184"
    sizes = "--torq-batch-sizes=1,4,18,126"
    profile = {"common": [budget], "decoder": [sizes]}
    inherited = ["--torq-max-nss-programs-size=12582912"]
    binding = "--iree-scheduling-optimize-bindings=false"
    assert decoder_compile_flags(export, inherited, "model", profile=profile) == [budget, binding, sizes]
    assert decoder_compile_flags(export, [], "lm_head", profile=profile) == [budget]

    args.batch_prefill_sizes = (1, 8)
    configure_batch_prefill(export, args)
    user_flags = ["--torq-max-nss-programs-size=67108864"]
    assert decoder_compile_flags(export, inherited + user_flags, "model", user_flags=user_flags, profile=profile) == [
        *user_flags, binding, "--torq-batch-sizes=1,8",
    ]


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
    exporter = SimpleNamespace(_context_length=256, _onnx_export_dtype=TensorProto.FLOAT,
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


def test_symbolic_export_does_not_write_batch_sizes_to_config(tmp_path):
    from support.model_export import StubExporter

    exporter = StubExporter(tmp_path, {"model": model(input_ids=[1, "sequence_length"])})
    exporter._symbolic_prefill, exporter._batch_prefill_sizes, exporter._context_length = True, (), 4
    validated = []
    exporter.validate_onnx = lambda: validated.append(True)
    exporter.export_onnx(cleanup=False)
    assert validated == [True]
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


def _release_profile_cases():
    from torq.models.gemma3.export import Gemma3ModelExporter, _resolve_hf_repo
    from torq.models.liquid.export import HF_REPO_BASE, LiquidModelExporter
    from torq.models.qwen import QWEN_MODELS
    from torq.models.qwen.export import QwenModelExporter

    models = [
        (Gemma3ModelExporter, _resolve_hf_repo("270m", True, None, False), ("fp32", "w8a8", "gptq-int4")),
        (Gemma3ModelExporter, _resolve_hf_repo("270m", False, None, False), ("fp32", "w8a8")),
        (LiquidModelExporter, HF_REPO_BASE["230m"], ("fp32", "w8a8")),
        (LiquidModelExporter, HF_REPO_BASE["350m"], ("fp32", "w8a8")),
        (QwenModelExporter, QWEN_MODELS["qwen2.5-0.5b-instruct"]["hf_repo"], ("gptq-int4",)),
        (QwenModelExporter, QWEN_MODELS["qwen3-0.6b"]["hf_repo"], ("gptq-int4",)),
    ]
    return [(cls, repo, precision, context) for cls, repo, precisions in models
            for precision in precisions for context in (256, 2048)]


def test_release_profiles_match_exporter_keys(monkeypatch):
    """Each release variant finds its profile; a key typo would silently fall back to probing without the budget."""
    import torq.model_export.onnx as onnx_export

    monkeypatch.setattr(onnx_export, "get_iree_version", lambda *_: "3.0.0")
    monkeypatch.setattr("torq.model_export.prefill.decoder_compile_flags", lambda *_args, profile, **_: profile)
    cases = _release_profile_cases()
    shipped = set()
    for cls in {case[0] for case in cases}:
        profiles = json.loads(cls.__new__(cls)._compile_flags_file().read_text())["3.0.0"]["batch_prefill"]
        shipped |= {(cls, repo, precision, int(context)) for repo, by_precision in profiles.items()
                    for precision, by_context in by_precision.items() for context in by_context}
    assert shipped == set(cases)
    for cls, repo, precision, context in cases:
        exporter = cls.__new__(cls)
        exporter.__dict__.update(
            _logger=logging.getLogger(__name__), _symbolic_prefill=True, _prefill_profile_repo=repo,
            _context_length=context, _model_dtype="fp32", _decoder_component="model",
            _component_precision={"model": precision})
        assert exporter._decoder_compile_flags([], "model")["decoder"], (repo, precision, context)
