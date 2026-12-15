# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import onnx_graphsurgeon as gs

from torq.models.yolo26_depth import image_size
from torq.models.yolo26_depth._inference import DepthMetadata, preprocess
from torq.models.yolo26_depth._surgery import cut_at_log_depth, replace_align_corners_resize

pytestmark = pytest.mark.unit


def _depth_tail_model() -> onnx.ModelProto:
    """Upsample -> conv -> the tail that Ultralytics exports: Clip -> Exp -> Mul -> 4x Resize."""
    rng = np.random.default_rng(0)
    constants = {
        "scales2": np.array([1, 1, 2, 2], np.float32),
        "scales4": np.array([1, 1, 4, 4], np.float32),
        "weights": rng.normal(size=(1, 3, 1, 1)).astype(np.float32),
        "lo": np.float32(-4), "hi": np.float32(5), "scale": np.float32(0.82),
    }
    nodes = [
        helper.make_node(
            "Resize", ["images", "", "scales2"], ["up"], mode="linear", coordinate_transformation_mode="align_corners"
        ),
        helper.make_node("Conv", ["up", "weights"], ["logits"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["logits", "lo", "hi"], ["clipped"]),
        helper.make_node("Exp", ["clipped"], ["exp"]),
        helper.make_node("Mul", ["exp", "scale"], ["depth"]),
        helper.make_node("Resize", ["depth", "", "scales4"], ["output0"], mode="linear"),
    ]
    graph = helper.make_graph(
        nodes, "depth",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 5, 7])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 1, 40, 56])],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    return onnx.shape_inference.infer_shapes(model)


def _run(model: onnx.ModelProto, x: np.ndarray, output: str | None = None) -> np.ndarray:
    if output:
        model = onnx.ModelProto.FromString(model.SerializeToString())
        model.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, None))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run([output] if output else None, {"images": x})[0]


def test_surgery_keeps_the_log_depth():
    source = _depth_tail_model()
    graph = gs.import_onnx(source)
    cut_at_log_depth(graph)
    assert replace_align_corners_resize(graph) == 1
    assert not {"Resize", "Exp", "Clip"} & {node.op for node in graph.nodes}
    edited = gs.export_onnx(graph)
    assert [out.name for out in edited.graph.output] == ["log_depth"]

    x = np.random.default_rng(1).random((1, 3, 5, 7), np.float32)
    np.testing.assert_allclose(_run(edited, x), _run(source, x, "logits"), atol=1e-5)


def test_cut_rejects_other_models():
    graph = gs.import_onnx(_depth_tail_model())
    graph.nodes = [node for node in graph.nodes if node.op != "Clip"]
    with pytest.raises(ValueError, match="Not a YOLO26 depth model"):
        cut_at_log_depth(graph)


def _metadata() -> DepthMetadata:
    return DepthMetadata("yolo26n-depth", 64, 16, 1 / 255, -128, 0.02, -96, 1.0, -0.19)


def test_depth_table_applies_range_and_calibration(tmp_path):
    metadata = _metadata()
    metadata.save(tmp_path / "model.json")
    assert DepthMetadata.load(tmp_path / "model.json") == metadata

    table = metadata.depth_table()
    assert table.shape == (256,) and np.all(np.diff(table) >= 0)
    assert table[128 - 96] == pytest.approx(np.exp(-0.19))              # log depth 0
    assert table[255] == pytest.approx(np.exp(223 * 0.02 - 0.19), rel=1e-5)


def test_preprocess_maps_pixels_to_int8():
    image = np.array([[[0, 128, 255]]], np.uint8)
    out = preprocess(image, _metadata())
    assert out.dtype == np.int8 and out.shape == (1, 1, 1, 3)
    assert out.ravel().tolist() == [-128, 0, 127]


def test_image_size_must_match_the_stride():
    assert image_size("448") == 448
    with pytest.raises(argparse.ArgumentTypeError):
        image_size("450")
