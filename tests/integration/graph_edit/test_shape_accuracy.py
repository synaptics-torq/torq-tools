# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnx_graphsurgeon as gs
import pytest

from support.graph_edit import (
    assert_model_outputs_close,
    clone_graph,
    graph,
    only_node,
    unrolled_concat_graph,
)
from torq.graph_edit.edits.shape import (
    BroadcastOpInputs,
    CollapseUnrolledConcat,
    ConstantBroadcastPolicy,
    EliminateTranspose,
    ReplaceLinearResizeWithMatMul,
    ReplaceScalarGatherWithSlice,
)


pytestmark = [pytest.mark.shape, pytest.mark.ort]


def test_data_preserving_transpose_elimination_is_numerically_equivalent():
    x = gs.Variable("x", dtype=np.float32, shape=[1, 2, 3])
    y = gs.Variable("y", dtype=np.float32, shape=[2, 1, 3])
    trans = gs.Node("Transpose", "transpose", inputs=[x], outputs=[y], attrs={"perm": [1, 0, 2]})
    original = graph(nodes=[trans], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    EliminateTranspose(edited, "integration").transform(edited.nodes[0])

    feeds = {"x": np.arange(6, dtype=np.float32).reshape(1, 2, 3)}
    assert_model_outputs_close(original, edited, feeds)


def test_materialized_constant_broadcast_is_numerically_equivalent():
    x = gs.Variable("x", dtype=np.float32, shape=[2, 3])
    bias = gs.Constant("bias", np.array([[1, 2, 3]], dtype=np.float32))
    y = gs.Variable("y", dtype=np.float32, shape=[2, 3])
    add = gs.Node("Add", "add", inputs=[x, bias], outputs=[y])
    original = graph(nodes=[add], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    BroadcastOpInputs(
        edited,
        "integration",
        ops=["Add"],
        inp_idx=[1],
        constants_policy=ConstantBroadcastPolicy.MATERIALIZE,
    ).transform(edited.nodes[0])

    feeds = {"x": np.arange(6, dtype=np.float32).reshape(2, 3)}
    assert_model_outputs_close(original, edited, feeds)


def test_collapsed_unrolled_concat_is_numerically_equivalent():
    original, _, _ = unrolled_concat_graph(v_len=4, extra_front=1)
    edited = clone_graph(original)
    edit = CollapseUnrolledConcat(edited, "integration", min_fanin=5)
    concat = only_node(edited, "Concat")
    assert edit.match(concat)
    edit.transform(concat)

    rng = np.random.default_rng(0)
    feeds = {
        "v": rng.standard_normal((1, 4, 8)).astype(np.float32),
        "tok0": rng.standard_normal((1, 1, 8)).astype(np.float32),
    }
    assert_model_outputs_close(original, edited, feeds)


def test_scalar_gather_as_slice_is_numerically_equivalent():
    x = gs.Variable("x", dtype=np.float32, shape=[3, 1, 2, 4])
    y = gs.Variable("y", dtype=np.float32, shape=[1, 2, 4])
    gather = gs.Node("Gather", "gather", inputs=[x, gs.Constant("idx", np.array(2, dtype=np.int64))], outputs=[y], attrs={"axis": 0})
    original = graph(nodes=[gather], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    ReplaceScalarGatherWithSlice(edited, "integration").transform(only_node(edited, "Gather"))

    feeds = {"x": np.arange(24, dtype=np.float32).reshape(3, 1, 2, 4)}
    assert_model_outputs_close(original, edited, feeds, rtol=0, atol=0)


@pytest.mark.parametrize("in_hw, out_hw", [((5, 5), (9, 9)), ((4, 6), (7, 11)), ((8, 8), (14, 14))])
def test_linear_resize_as_matmuls_is_numerically_equivalent(in_hw, out_hw):
    x = gs.Variable("x", dtype=np.float32, shape=[1, 3, *in_hw])
    y = gs.Variable("y", dtype=np.float32, shape=[1, 3, *out_hw])
    resize = gs.Node(
        "Resize", "resize",
        inputs=[x, gs.Variable.empty(), gs.Variable.empty(), gs.Constant("sizes", np.array([1, 3, *out_hw], dtype=np.int64))],
        outputs=[y], attrs={"mode": "linear", "coordinate_transformation_mode": "align_corners"},
    )
    original = graph(nodes=[resize], inputs=[x], outputs=[y])
    edited = clone_graph(original)
    ReplaceLinearResizeWithMatMul(edited, "integration").transform(only_node(edited, "Resize"))

    feeds = {"x": np.random.default_rng(0).standard_normal((1, 3, *in_hw)).astype(np.float32)}
    assert_model_outputs_close(original, edited, feeds, rtol=1e-4, atol=1e-5)
