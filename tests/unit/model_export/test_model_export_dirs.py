# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Export-directory lifecycle for :class:`OnnxModelExporterBase`.

The export dir must only be reset by ``export_onnx``, never by merely
constructing an exporter -- otherwise read-only commands like
``--view-graph-edits`` destroy a previous export's artifacts.
"""

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from onnx import TensorProto, helper, numpy_helper

from support.model_export import StubExporter


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("static_models", "weight_quantization", "variant"),
    [(True, None, "fp32/static"), (False, None, "fp32/dynamic"), (True, "int4", "quantized/static")],
)
def test_qwen_compiled_dir_is_inside_onnx_variant(tmp_path, static_models, weight_quantization, variant):
    from torq.models.qwen.export import QwenModelExporter

    exporter = QwenModelExporter.__new__(QwenModelExporter)
    exporter._onnx_source_dir = tmp_path
    exporter._models_dir = tmp_path
    exporter._model_dtype = "fp32"
    exporter._static_models = static_models
    exporter._weight_quantization = weight_quantization

    _, _, _, compiled_dir = exporter._setup_dirs()

    assert compiled_dir == tmp_path / "export" / "onnx" / variant / "compiled"


def test_qwen_weight_quantization_preserves_fp32_onnx(tmp_path, monkeypatch):
    from torq.models.qwen.export import QwenModelExporter

    weight = numpy_helper.from_array(np.ones((64, 16), dtype=np.float32), "weight")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"], name="matmul")],
        "main",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    source = tmp_path / "source"
    source.mkdir()
    path = source / "model.onnx"
    onnx.save(model, path, save_as_external_data=True, location="weights.data")

    exporter = QwenModelExporter.__new__(QwenModelExporter)
    exporter._prepared = True
    exporter._export_dir = source
    exporter._quantize_dir = tmp_path / "quantized"
    exporter._export_paths = {"model": path}
    exporter._component_precision = {}
    exporter._weight_quantization = "int4"
    exporter._split_model = False
    exporter._gptq_checkpoint = None
    monkeypatch.setattr(exporter, "_write_compile_flags_snapshot", lambda _path: None)

    exporter.weight_quantize_models()

    assert exporter._component_precision["model"] == "int4"
    quantized = exporter._export_paths["model"]
    assert quantized.parent == exporter._quantize_dir
    onnx.checker.check_model(quantized, full_check=True)
    dql = onnx.load(quantized).graph.node[0]
    assert dql.op_type == "DequantizeLinear"
    assert onnx.load(path).graph.node[0].op_type == "MatMul"


def _identity_model() -> onnx.ModelProto:
    inp = gs.Variable("x", dtype=np.float32, shape=[2])
    out = gs.Variable("y", dtype=np.float32, shape=[2])
    graph = gs.Graph(
        nodes=[gs.Node("Identity", "id", inputs=[inp], outputs=[out])],
        inputs=[inp],
        outputs=[out],
        opset=17,
    )
    return gs.export_onnx(graph)


def test_bf16_source_is_rejected_before_resetting_export_dir(tmp_path):
    model = _identity_model()
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.BFLOAT16
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    artifact = export_dir / "model.onnx"
    artifact.write_bytes(b"previous export")

    exporter = StubExporter(tmp_path, {"model": model})
    with pytest.raises(ValueError, match="uses BF16 ONNX"):
        exporter.export_onnx(validate=False)
    assert artifact.read_bytes() == b"previous export"


def test_construction_leaves_existing_export_artifacts_untouched(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir(parents=True)
    artifact = export_dir / "model.onnx"
    artifact.write_bytes(b"previous export")

    StubExporter(tmp_path, {"model": _identity_model()})

    assert artifact.read_bytes() == b"previous export"


def test_export_onnx_resets_stale_artifacts(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir(parents=True)
    stale = export_dir / "stale_lm_head.onnx"
    stale.write_bytes(b"stale")

    exporter = StubExporter(tmp_path, {"model": _identity_model()})
    exporter.export_onnx(validate=False)

    assert not stale.exists()
    assert (export_dir / "model.onnx").exists()


def test_export_onnx_resets_stale_compiled_artifacts(tmp_path):
    """Compiled vmfbs live in the variant dir's compiled/ subdir; regenerating
    the variant's ONNX must wipe them so no stale vmfb outlives its source."""
    compiled = tmp_path / "export" / "compiled"
    compiled.mkdir(parents=True)
    stale = compiled / "model.vmfb"
    stale.write_bytes(b"stale vmfb")

    exporter = StubExporter(tmp_path, {"model": _identity_model()})
    exporter.export_onnx(validate=False)

    assert not compiled.exists()
    assert (tmp_path / "export" / "model.onnx").exists()


def test_export_onnx_for_quantized_run_preserves_base_compiled_dir(tmp_path):
    """A quantized run only regenerates the base-dtype ONNX as its *input*: the base
    variant's own compiled/ (from an earlier plain run) must survive, while
    other stale artifacts in the base dir are still wiped."""
    compiled = tmp_path / "export" / "compiled"
    compiled.mkdir(parents=True)
    vmfb = compiled / "model.vmfb"
    vmfb.write_bytes(b"fp32 vmfb")
    stale = tmp_path / "export" / "stale_lm_head.onnx"
    stale.write_bytes(b"stale")

    exporter = StubExporter(tmp_path, {"model": _identity_model()}, dynamic_quantize=True)
    exporter.export_onnx(validate=False)

    assert (tmp_path / "export" / "model.onnx").exists()
    assert vmfb.read_bytes() == b"fp32 vmfb"
    assert not stale.exists()


def test_construction_does_not_download_or_load_the_source_model(tmp_path):
    """`--view-graph-edits` builds an exporter purely to render its edit plan."""
    exporter = StubExporter(tmp_path, {"model": _identity_model()})

    assert (exporter.setup_calls, exporter.load_calls) == (0, 0)
    assert exporter.describe_graph_edits() == {}


def test_export_onnx_prepares_once(tmp_path):
    exporter = StubExporter(tmp_path, {"model": _identity_model()})

    exporter.export_onnx(validate=False)
    exporter.export_onnx(validate=False)

    assert (exporter.setup_calls, exporter.load_calls) == (1, 1)


def test_dynamic_export_preserves_source_chat_template(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "chat_template.jinja").write_text("{{ messages }}")
    (source / "tokenizer_config.json").write_text('{"chat_template": "custom"}')
    exporter = StubExporter(tmp_path, {"model": _identity_model()})

    exporter.export_onnx(validate=False)

    assert (tmp_path / "export" / "chat_template.jinja").read_text() == "{{ messages }}"
    assert (tmp_path / "export" / "tokenizer_config.json").read_text() == '{"chat_template": "custom"}'


def test_dynamic_quantize_models_quantizes_and_updates_export_paths(tmp_path):
    exporter = StubExporter(tmp_path, {"model": _identity_model()}, dynamic_quantize=True)
    exporter.export_onnx(validate=False)

    exporter.dynamic_quantize_models(skip_preprocess=True)

    quantized_path = tmp_path / "quantize" / "model.onnx"
    assert quantized_path.exists()
    assert exporter._export_paths["model"] == quantized_path


def test_dynamic_quantize_models_resets_stale_artifacts(tmp_path):
    quantize_dir = tmp_path / "quantize"
    quantize_dir.mkdir(parents=True)
    stale = quantize_dir / "stale.onnx"
    stale.write_bytes(b"stale")

    exporter = StubExporter(tmp_path, {"model": _identity_model()}, dynamic_quantize=True)
    exporter.export_onnx(validate=False)
    exporter.dynamic_quantize_models(skip_preprocess=True)

    assert not stale.exists()


def test_dynamic_quantize_models_skip_list_copies_without_quantizing(tmp_path):
    exporter = StubExporter(tmp_path, {"model": _identity_model()}, dynamic_quantize=True)
    exporter.export_onnx(validate=False)
    original_bytes = (tmp_path / "export" / "model.onnx").read_bytes()

    exporter.dynamic_quantize_models(skip=["model"], skip_preprocess=True)

    quantized_path = tmp_path / "quantize" / "model.onnx"
    assert quantized_path.read_bytes() == original_bytes
    assert exporter._export_paths["model"] == quantized_path


def test_dynamic_quantize_models_copies_runtime_assets_from_export_dir(tmp_path):
    exporter = StubExporter(tmp_path, {"model": _identity_model()}, dynamic_quantize=True)
    exporter.export_onnx(validate=False)
    export_dir = tmp_path / "export"
    (export_dir / "config.json").write_text("{}")
    (export_dir / "extra_data.npy").write_bytes(b"npy-bytes")

    exporter.dynamic_quantize_models(skip_preprocess=True)

    quantize_dir = tmp_path / "quantize"
    assert (quantize_dir / "config.json").read_text() == "{}"
    assert (quantize_dir / "extra_data.npy").read_bytes() == b"npy-bytes"
