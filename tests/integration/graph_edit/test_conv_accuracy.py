# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnx_graphsurgeon as gs
import pytest

from support.graph_edit import (
    assert_model_outputs_close,
    clone_graph,
    conv_bn_graph,
    conv_integer_graph,
    graph,
    only_node,
)
from torq.graph_edit.edits.conv import (
    ConvIntegerToMatMulInteger,
    DecomposeStridedConv1D,
    FoldConvBatchNorm,
    WidenStridedDepthwiseConv,
)


pytestmark = [pytest.mark.conv, pytest.mark.ort]


def test_decomposed_strided_conv1d_is_numerically_equivalent():
    x = gs.Variable("x", dtype=np.float32, shape=[1, 2, 5])
    w = gs.Constant("w", np.arange(18, dtype=np.float32).reshape(3, 2, 3) / 10.0)
    b = gs.Constant("b", np.array([0.5, -1.0, 2.0], dtype=np.float32))
    y = gs.Variable("y", dtype=np.float32, shape=[1, 3, 2])
    conv = gs.Node("Conv", "conv", inputs=[x, w, b], outputs=[y], attrs={"kernel_shape": [3], "strides": [2], "pads": [0, 0], "group": 1})
    original = graph(nodes=[conv], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    DecomposeStridedConv1D(edited, "integration").transform(edited.nodes[0])

    feeds = {"x": np.arange(10, dtype=np.float32).reshape(1, 2, 5) / 7.0}
    assert_model_outputs_close(original, edited, feeds, rtol=1e-5, atol=1e-5)


def test_widened_depthwise_conv_is_numerically_equivalent_after_slice():
    x = gs.Variable("x", dtype=np.dtype(np.float32), shape=[1, 2, 5])
    w = gs.Constant("w", np.array([[[1, 0, -1]], [[0.5, 1.0, 0.5]]], dtype=np.float32))
    y = gs.Variable("y", dtype=np.dtype(np.float32), shape=[1, 2, 2])
    conv = gs.Node("Conv", "conv", inputs=[x, w], outputs=[y], attrs={"kernel_shape": [3], "strides": [2], "pads": [0, 0], "group": 2})
    original = graph(nodes=[conv], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    WidenStridedDepthwiseConv(edited, "integration").transform(edited.nodes[0])

    feeds = {"x": np.arange(10, dtype=np.float32).reshape(1, 2, 5) / 5.0}
    assert_model_outputs_close(original, edited, feeds)


def test_folded_conv_batchnorm_is_numerically_equivalent():
    original, _, _, _ = conv_bn_graph(
        np.arange(54, dtype=np.float32).reshape(2, 3, 3, 3) / 27.0,
        np.array([2.0, 0.5], dtype=np.float32).reshape(1, 2, 1, 1),
        np.array([10.0, -3.0], dtype=np.float32).reshape(1, 2, 1, 1),
        bias_values=np.array([0.5, -1.0], dtype=np.float32),
    )
    edited = clone_graph(original)
    edit = FoldConvBatchNorm(edited, "integration")
    conv_edited = only_node(edited, "Conv")
    assert edit.match(conv_edited)
    edit.transform(conv_edited)

    feeds = {"x": np.random.default_rng(0).standard_normal((1, 3, 4, 4)).astype(np.float32)}
    assert_model_outputs_close(original, edited, feeds)


@pytest.mark.parametrize(
    "kernel, strides, pads, in_hw, producer",
    [
        ((3, 3), (1, 1), (1, 1, 1, 1), (6, 5), None),            # padded 3x3
        ((3, 3), (2, 2), (1, 1, 1, 1), (9, 9), None),            # strided, odd input
        ((1, 1), (1, 1), (0, 0, 0, 0), (4, 4), None),            # pointwise
        ((2, 2), (2, 2), (0, 0, 0, 0), (8, 6), None),            # patch embedding
        ((3, 3), (1, 1), (1, 1, 1, 1), (4, 4), "ConvTranspose"),  # taps gathered in NCHW
    ],
)
def test_conv_integer_as_matmul_integer_is_bit_exact(kernel, strides, pads, in_hw, producer):
    rng = np.random.default_rng(0)
    weight = rng.integers(-127, 128, size=(4, 3, *kernel)).astype(np.int8)
    bias = rng.standard_normal(4).astype(np.float32)
    original, _ = conv_integer_graph(weight, in_hw, strides=strides, pads=pads, bias=bias, producer=producer)
    edited = clone_graph(original)
    ConvIntegerToMatMulInteger(edited, "integration").transform(only_node(edited, "ConvInteger"))

    # signed input: the activation zero point is not 0 and the padding must quantize to it
    feeds = {"x": rng.standard_normal((1, 3, *in_hw)).astype(np.float32) * 3.0 - 1.0}
    assert_model_outputs_close(original, edited, feeds, rtol=0, atol=0)
