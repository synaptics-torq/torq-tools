# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnx_graphsurgeon as gs
import pytest

from support.graph_edit import conv_bn_graph, conv_integer_graph, graph
from torq.graph_edit.edits.conv import (
    ConvIntegerToMatMulInteger,
    DecomposeStridedConv1D,
    FoldConvBatchNorm,
    WidenStridedDepthwiseConv,
)


pytestmark = pytest.mark.conv


def test_widen_strided_depthwise_conv_adds_trailing_pad_and_slice():
    x = gs.Variable("x", dtype=np.dtype(np.float32), shape=[1, 2, 5])
    w = gs.Constant("w", np.ones((2, 1, 3), dtype=np.float32))
    y = gs.Variable("y", dtype=np.dtype(np.float32), shape=[1, 2, 2])
    conv = gs.Node(
        "Conv",
        "conv",
        inputs=[x, w],
        outputs=[y],
        attrs={"kernel_shape": [3], "strides": [2], "group": 2, "pads": [0, 0]},
    )
    g = graph(nodes=[conv], inputs=[x], outputs=[y])

    edit = WidenStridedDepthwiseConv(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    assert conv.outputs[0].name == "y_widened"
    assert conv.attrs["pads"] == [0, 6]
    assert g.outputs[0].name == "y"
    assert any(node.op == "Slice" for node in g.nodes)


def test_widen_strided_depthwise_conv_skips_non_depthwise_conv():
    x = gs.Variable("x", dtype=np.float32, shape=[1, 2, 5])
    w = gs.Constant("w", np.ones((4, 2, 3), dtype=np.float32))
    y = gs.Variable("y", dtype=np.float32, shape=[1, 4, 2])
    conv = gs.Node("Conv", "conv", inputs=[x, w], outputs=[y], attrs={"kernel_shape": [3], "strides": [2], "group": 1, "pads": [0, 0]})

    assert not WidenStridedDepthwiseConv(graph(nodes=[conv], inputs=[x], outputs=[y]), "unit").match(conv)


def test_decompose_strided_conv1d_replaces_general_conv_output():
    data = gs.Variable("data", dtype=np.float32, shape=[1, 2, 5])
    weight = gs.Constant("weight", np.ones((3, 2, 3), dtype=np.float32))
    bias = gs.Constant("bias", np.ones((3,), dtype=np.float32))
    out = gs.Variable("conv_out", dtype=np.float32, shape=[1, 3, 2])
    conv = gs.Node(
        "Conv",
        "conv",
        inputs=[data, weight, bias],
        outputs=[out],
        attrs={"kernel_shape": [3], "strides": [2], "group": 1, "pads": [0, 0]},
    )
    g = graph(nodes=[conv], inputs=[data], outputs=[out])

    edit = DecomposeStridedConv1D(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    assert conv.outputs == []
    assert {"Slice", "Concat", "MatMul", "Add", "Transpose"}.issubset({node.op for node in g.nodes if node.outputs})
    assert g.outputs[0].name == "conv_out"


def test_decompose_strided_conv1d_replaces_single_channel_unsqueeze_case():
    raw = gs.Variable("raw", dtype=np.float32, shape=[1, 8])
    data = gs.Variable("data", dtype=np.float32, shape=[1, 1, 8])
    weight = gs.Constant("weight", np.ones((2, 1, 3), dtype=np.float32))
    out = gs.Variable("conv_out", dtype=np.float32, shape=[1, 2, 3])
    unsq = gs.Node("Unsqueeze", "unsq", inputs=[raw, gs.Constant("axes", np.array([1], dtype=np.int64))], outputs=[data])
    conv = gs.Node(
        "Conv",
        "conv",
        inputs=[data, weight],
        outputs=[out],
        attrs={"kernel_shape": [3], "strides": [2], "group": 1, "pads": [0, 0]},
    )
    g = graph(nodes=[unsq, conv], inputs=[raw], outputs=[out])

    edit = DecomposeStridedConv1D(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    assert conv.outputs == []
    assert unsq.outputs == []
    assert any(node.name == "conv_matmul" for node in g.nodes)


def test_fold_conv_batchnorm_folds_scale_and_shift():
    w = np.ones((2, 3, 3, 3), dtype=np.float32)
    g, conv, mul, add = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
    )

    edit = FoldConvBatchNorm(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    np.testing.assert_array_equal(conv.inputs[1].values[0], np.full((3, 3, 3), 2.0))
    np.testing.assert_array_equal(conv.inputs[1].values[1], np.full((3, 3, 3), 3.0))
    np.testing.assert_array_equal(conv.inputs[2].values, [10.0, 20.0])
    assert conv.outputs[0].name == "add_out"
    assert g.outputs[0] is conv.outputs[0]
    assert mul.outputs == []
    assert add.outputs == []


def test_fold_conv_batchnorm_composes_existing_bias():
    w = np.ones((2, 3, 3, 3), dtype=np.float32)
    g, conv, _, _ = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
        bias_values=np.array([1.0, -1.0], dtype=np.float32),
    )

    edit = FoldConvBatchNorm(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    np.testing.assert_array_equal(conv.inputs[2].values, [12.0, 17.0])  # c*s + b


def test_fold_conv_batchnorm_accepts_scalar_and_conv1d():
    w = np.ones((2, 3, 5), dtype=np.float32)
    g, conv, _, _ = conv_bn_graph(
        w,
        np.array(2.0, dtype=np.float32),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1),
    )

    edit = FoldConvBatchNorm(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    np.testing.assert_array_equal(conv.inputs[1].values, np.full((2, 3, 5), 2.0))
    np.testing.assert_array_equal(conv.inputs[2].values, [10.0, 20.0])


def test_fold_conv_batchnorm_rejects_last_axis_broadcast():
    # A rank-1 [C] constant broadcasts onto the LAST axis of the NCHW output,
    # not the channel axis; folding it per-channel would miscompile.
    w = np.ones((2, 3, 3, 3), dtype=np.float32)
    g, conv, _, _ = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
    )

    assert not FoldConvBatchNorm(g, "unit").match(conv)


def test_fold_conv_batchnorm_rejects_second_consumer():
    w = np.ones((2, 3, 3, 3), dtype=np.float32)
    g, conv, _, _ = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
        extra_consumer=True,
    )

    assert not FoldConvBatchNorm(g, "unit").match(conv)


def test_fold_conv_batchnorm_rejects_activation_add_and_nonconst_weight():
    w = np.ones((2, 3, 3, 3), dtype=np.float32)
    g, conv, mul, add = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
    )
    residual = gs.Variable("residual", dtype=np.float32, shape=[1, 2, 4, 4])
    add.inputs = [mul.outputs[0], residual]
    g.inputs.append(residual)
    assert not FoldConvBatchNorm(g, "unit").match(conv)

    g2, conv2, _, _ = conv_bn_graph(
        w,
        np.array([2.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, 20.0], dtype=np.float32).reshape(1, 2, 1, 1),
    )
    w_var = gs.Variable("w_var", dtype=np.float32, shape=[2, 3, 3, 3])
    conv2.inputs[1] = w_var
    g2.inputs.append(w_var)
    assert not FoldConvBatchNorm(g2, "unit").match(conv2)


def _ops(g):
    return [node.op for node in g.nodes if node.outputs]


def test_conv_integer_to_matmul_integer_gathers_taps_from_the_quantized_tensor():
    weight = np.arange(2 * 3 * 3 * 3, dtype=np.int8).reshape(2, 3, 3, 3)
    g, conv = conv_integer_graph(weight, (5, 5), pads=(1, 1, 1, 1))

    edit = ConvIntegerToMatMulInteger(g, "unit")
    assert edit.match(conv)
    edit.transform(conv)

    assert conv.outputs == []
    ops = _ops(g)
    assert ops.count("Slice") == 9 and ops.count("MatMulInteger") == 1 and ops.count("Pad") == 1
    dql = next(node for node in g.nodes if node.op == "DynamicQuantizeLinear")
    assert dql.inputs[0].inputs[0].op == "Pad"                       # quantized once, after the float padding
    assert all(node.inputs[0] is dql.outputs[0] for node in g.nodes if node.op == "Slice")
    matmul = next(node for node in g.nodes if node.op == "MatMulInteger")
    assert matmul.inputs[1].values.shape == (27, 2)
    assert matmul.outputs[0].shape == [1, 25, 2]
    assert g.outputs[0].shape == [1, 2, 5, 5]


def test_conv_integer_to_matmul_integer_1x1_needs_no_taps():
    g, conv = conv_integer_graph(np.ones((4, 3, 1, 1), dtype=np.int8), (4, 4))

    ConvIntegerToMatMulInteger(g, "unit").transform(conv)

    ops = _ops(g)
    assert "Slice" not in ops and "Concat" not in ops and "Pad" not in ops
    assert next(node for node in g.nodes if node.op == "MatMulInteger").inputs[1].values.shape == (3, 4)


def test_conv_integer_to_matmul_integer_patch_embedding_uses_reshape_transpose():
    g, conv = conv_integer_graph(np.ones((6, 3, 2, 2), dtype=np.int8), (8, 8), strides=(2, 2))

    ConvIntegerToMatMulInteger(g, "unit").transform(conv)

    ops = _ops(g)
    assert "Slice" not in ops
    dql = next(node for node in g.nodes if node.op == "DynamicQuantizeLinear")
    assert dql.inputs[0].shape == [1, 16, 12]


def test_conv_integer_to_matmul_integer_keeps_nchw_after_conv_transpose():
    g, conv = conv_integer_graph(np.ones((2, 3, 3, 3), dtype=np.int8), (4, 4), pads=(1, 1, 1, 1), producer="ConvTranspose")

    ConvIntegerToMatMulInteger(g, "unit").transform(conv)

    up = next(node for node in g.nodes if node.op == "ConvTranspose")
    assert [node.op for node in up.outputs[0].outputs] == ["Pad"]     # no layout Transpose right after it
    assert next(node for node in g.nodes if node.op == "Concat").attrs["axis"] == 1


def test_conv_integer_to_matmul_integer_rejects_grouped_and_shared_quantization():
    g, conv = conv_integer_graph(np.ones((2, 3, 3, 3), dtype=np.int8), (4, 4), pads=(1, 1, 1, 1))
    conv.attrs["group"] = 3
    assert not ConvIntegerToMatMulInteger(g, "unit").match(conv)

    g, conv = conv_integer_graph(np.ones((2, 3, 3, 3), dtype=np.int8), (4, 4), pads=(1, 1, 1, 1))
    other = gs.Variable("other", dtype=np.float32, shape=[1, 3, 4, 4])
    g.nodes.append(gs.Node("Cast", "second_user", inputs=[conv.inputs[0]], outputs=[other], attrs={"to": 1}))
    g.outputs.append(other)
    assert not ConvIntegerToMatMulInteger(g, "unit").match(conv)
