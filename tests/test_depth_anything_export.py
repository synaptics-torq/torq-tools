# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest

from support.graph_edit import graph, to_model
from torq.models.depth_anything import image_size
from torq.models.depth_anything.export import DepthAnythingModelExporter


def test_image_size_accepts_multiples_of_the_patch_size():
    assert image_size("196") == 196
    assert image_size("518") == 518


@pytest.mark.parametrize("value", ["192", "0", "-14", "200"])
def test_image_size_rejects_other_sizes(value):
    with pytest.raises(argparse.ArgumentTypeError):
        image_size(value)


def test_exporter_rejects_unknown_variant_and_size():
    with pytest.raises(ValueError):
        DepthAnythingModelExporter(192)
    with pytest.raises(ValueError):
        DepthAnythingModelExporter(196, "turbo")


@pytest.mark.parametrize("variant, expects_gelu_edit", [("exact", False), ("fast", True), ("fastest", True)])
def test_graph_edit_plan_follows_the_variant(variant, expects_gelu_edit):
    names = [spec.name for spec in DepthAnythingModelExporter(196, variant).graph_edit_blocks()["model.nss"]]

    assert ("ReplaceErfGelu" in names) is expects_gelu_edit
    assert names[-3:] == ["ConvIntegerToMatMulInteger", "ReplaceScalarGatherWithSlice", "ReplaceLinearResizeWithMatMul"]


def _quantized_conv(prefix, x, weight, hw):
    """DynamicQuantizeLinear -> ConvInteger -> Cast -> Mul -> Add(bias) on ``x``; returns (nodes, output)."""
    cout, cin, kh, _ = weight.shape
    pad = kh // 2
    v = lambda name, dtype, shape: gs.Variable(f"{prefix}_{name}", dtype=dtype, shape=shape)
    q, scale, zp = v("q", np.uint8, [1, cin, *hw]), v("scale", np.float32, []), v("zp", np.uint8, [])
    acc, acc_f = v("acc", np.int32, [1, cout, *hw]), v("acc_f", np.float32, [1, cout, *hw])
    out_scale, scaled, out = v("out_scale", np.float32, []), v("scaled", np.float32, [1, cout, *hw]), v("out", np.float32, [1, cout, *hw])
    nodes = [
        gs.Node("DynamicQuantizeLinear", f"{prefix}_quantize", inputs=[x], outputs=[q, scale, zp]),
        gs.Node("ConvInteger", f"{prefix}_conv", inputs=[q, gs.Constant(f"{prefix}_w", weight), zp, gs.Constant(f"{prefix}_wzp", np.array(0, np.int8))],
                outputs=[acc], attrs={"kernel_shape": [kh, kh], "pads": [pad] * 4, "strides": [1, 1], "dilations": [1, 1], "group": 1}),
        gs.Node("Cast", f"{prefix}_cast", inputs=[acc], outputs=[acc_f], attrs={"to": onnx.TensorProto.FLOAT}),
        gs.Node("Mul", f"{prefix}_scales", inputs=[scale, gs.Constant(f"{prefix}_ws", np.array(0.01, np.float32))], outputs=[out_scale]),
        gs.Node("Mul", f"{prefix}_dequant", inputs=[acc_f, out_scale], outputs=[scaled]),
        gs.Node("Add", f"{prefix}_bias", inputs=[scaled, gs.Constant(f"{prefix}_b", np.zeros((1, cout, 1, 1), np.float32))], outputs=[out]),
    ]
    return nodes, out


def _depth_head_tail(low=(4, 4), high=(7, 7)):
    """Resize -> conv3x3 -> ReLU -> conv1x1 -> ReLU -> Squeeze, the end of the DPT head."""
    rng = np.random.default_rng(0)
    x = gs.Variable("features", dtype=np.float32, shape=[1, 3, *low])
    up = gs.Variable("upsampled", dtype=np.float32, shape=[1, 3, *high])
    resize = gs.Node(
        "Resize", "resize",
        inputs=[x, gs.Variable.empty(), gs.Variable.empty(), gs.Constant("sizes", np.array([1, 3, *high], dtype=np.int64))],
        outputs=[up], attrs={"mode": "linear", "coordinate_transformation_mode": "align_corners"},
    )
    conv_a, a = _quantized_conv("a", up, rng.integers(-20, 20, (3, 3, 3, 3)).astype(np.int8), high)
    a_relu = gs.Variable("a_relu", dtype=np.float32, shape=[1, 3, *high])
    conv_b, b = _quantized_conv("b", a_relu, rng.integers(-20, 20, (1, 3, 1, 1)).astype(np.int8), high)
    b_relu = gs.Variable("b_relu", dtype=np.float32, shape=[1, 1, *high])
    depth = gs.Variable("depth", dtype=np.float32, shape=[1, *high])
    nodes = [resize, *conv_a, gs.Node("Relu", "relu_a", inputs=[a], outputs=[a_relu]), *conv_b,
             gs.Node("Relu", "relu_b", inputs=[b], outputs=[b_relu]),
             gs.Node("Squeeze", "squeeze", inputs=[b_relu, gs.Constant("axes", np.array([1], dtype=np.int64))], outputs=[depth])]
    return graph(nodes=nodes, inputs=[x], outputs=[depth], opset=14)


def test_final_upsample_moves_after_the_output_convolutions():
    g = _depth_head_tail()

    assert DepthAnythingModelExporter._move_final_upsample_after_output_convs(g)

    model = onnx.shape_inference.infer_shapes(to_model(g))
    moved = gs.import_onnx(model)
    resize = next(node for node in moved.nodes if node.op == "Resize")
    assert resize.inputs[0].inputs[0].op == "Relu"                     # now fed by the last ReLU
    assert resize.inputs[3].values.tolist() == [1, 1, 7, 7]            # one channel is upsampled
    assert resize.outputs[0].outputs[0].op == "Squeeze"
    conv_inputs = [node.inputs[0].shape for node in moved.nodes if node.op == "ConvInteger"]
    assert conv_inputs == [[1, 3, 4, 4], [1, 3, 4, 4]]                 # both convolutions on the low-resolution grid
    assert moved.outputs[0].shape == [1, 7, 7]


def test_final_upsample_is_left_alone_without_the_expected_tail():
    x = gs.Variable("x", dtype=np.float32, shape=[1, 1, 4, 4])
    y = gs.Variable("y", dtype=np.float32, shape=[1, 4, 4])
    g = graph(nodes=[gs.Node("Squeeze", "squeeze", inputs=[x, gs.Constant("axes", np.array([1], dtype=np.int64))], outputs=[y])],
              inputs=[x], outputs=[y])

    assert not DepthAnythingModelExporter._move_final_upsample_after_output_convs(g)
