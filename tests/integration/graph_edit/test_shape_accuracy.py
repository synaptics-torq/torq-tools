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
    ResolveAttentionReshape,
)


pytestmark = [pytest.mark.shape, pytest.mark.ort]


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("fixed_batch", [False, True])
def test_projection_reshape_keeps_only_sequence_inferred(bias, fixed_batch):
    x = gs.Variable("x", dtype=np.float32, shape=[1, "sequence_length", 8])
    g = graph(nodes=[], inputs=[x], outputs=[])

    def op(kind, name, inputs, **attrs):
        return g.layer(op=kind, name=name, inputs=inputs, attrs=attrs,
                       outputs=[gs.Variable(name, dtype=np.int64 if kind in ("Shape", "Gather", "Unsqueeze", "Concat") else np.float32)])[0]

    shape = op("Shape", "shape", [x])
    parts = [op("Unsqueeze", f"axis{i}", [op("Gather", f"dim{i}", [shape, np.array(i, np.int64)], axis=0), np.array([0], np.int64)]) for i in (0, 1)]
    if fixed_batch:
        parts[0] = gs.Constant("batch", np.array([1], np.int64))
    target = op("Concat", "target", [*parts, np.array([-1], np.int64), np.array([4], np.int64)], axis=0)
    y = op("MatMul", "projection", [x, np.arange(128, dtype=np.float32).reshape(8, 16)/128])
    if bias:
        y = op("Add", "bias", [y, np.ones(16, np.float32)])
    output = op("Reshape", "output", [y, target])
    output.shape = [1, "sequence_length", 4, 4]
    heads = op("Transpose", "heads", [output], perm=[0, 2, 1, 3])
    head_view = op("Reshape", "head_view", [heads, np.array([1, 4, -1, 4], np.int64)])
    rows = op("Transpose", "rows", [head_view], perm=[0, 2, 1, 3])
    rows.shape = [1, None, None, 4]
    merge_target = op("Concat", "merge_target", [*parts, np.array([-1], np.int64)], axis=0)
    merged = op("Reshape", "merged", [rows, merge_target])
    merged.shape = [1, "sequence_length", 16]
    g.outputs = [output, merged]
    edited = clone_graph(g)
    edit = ResolveAttentionReshape(edited, "test")
    reshapes = [node for node in edited.nodes if edit.match(node)]
    for reshape, target in zip(reshapes, ([1, -1, 4, 4], [1, -1, 16]), strict=True):
        assert edit.match(reshape)
        edit.transform(reshape)
        np.testing.assert_array_equal(reshape.inputs[1].values, target)
    for size in (1, 3, 8):
        assert_model_outputs_close(g, edited, {"x": np.arange(size*8, dtype=np.float32).reshape(1, size, 8)})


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
