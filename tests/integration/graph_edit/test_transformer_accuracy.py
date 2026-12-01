# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest

from support.graph_edit import clone_graph, graph, run_model
from torq.graph_edit.edits.transformer import MaskFutureAttentionScores, ReplaceDynamicKVCache
from torq.graph_edit.edits import DecoderGraphEditor


pytestmark = [pytest.mark.transformer, pytest.mark.ort]


def test_static_kv_cache_update_matches_expected_position_blend():
    past = gs.Variable("past", dtype=np.float32, shape=[1, 1, 4, 2])
    new = gs.Variable("new", dtype=np.float32, shape=[1, 1, 4, 2])
    cur_len = gs.Variable("cur_len", dtype=np.int64, shape=[1, 1, 1, 1])
    present = gs.Variable("present", dtype=np.float32, shape=[1, 1, 4, 2])
    concat = gs.Node("Concat", "present_concat", inputs=[past, new], outputs=[present], attrs={"axis": -2})
    g = graph(nodes=[concat], inputs=[past, new, cur_len], outputs=[present])
    ReplaceDynamicKVCache(g, "integration", cur_len=cur_len, max_tokens=4).transform(concat)

    past_value = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)
    new_value = np.full((1, 1, 4, 2), 99, dtype=np.float32)
    actual = run_model(g, {"past": past_value, "new": new_value, "cur_len": np.array([[[[2]]]], dtype=np.int64)})["present"]
    expected = past_value.copy()
    expected[:, :, 2:3, :] = new_value[:, :, 2:3, :]
    np.testing.assert_array_equal(actual, expected)


def test_static_kv_cache_chunk_update_places_each_row():
    past = gs.Variable("past", dtype=np.float32, shape=[1, 1, 4, 2])
    new = gs.Variable("new", dtype=np.float32, shape=[1, 1, 2, 2])
    cur_len = gs.Variable("cur_len", dtype=np.int64, shape=[1])
    present = gs.Variable("present", dtype=np.float32, shape=[1, 1, 4, 2])
    concat = gs.Node("Concat", "present_concat", inputs=[past, new], outputs=[present], attrs={"axis": -2})
    g = graph(nodes=[concat], inputs=[past, new, cur_len], outputs=[present])
    ReplaceDynamicKVCache(g, "integration", cur_len=cur_len, max_tokens=4, chunk_len=2).transform(concat)

    past_value = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)
    new_value = np.array([[[[20, 21], [30, 31]]]], dtype=np.float32)
    actual = run_model(
        g,
        {"past": past_value, "new": new_value, "cur_len": np.array([1], dtype=np.int64)},
    )["present"]
    expected = past_value.copy()
    expected[:, :, 1:3, :] = new_value
    np.testing.assert_array_equal(actual, expected)


def test_attention_future_mask_matches_expected_softmax():
    scores = gs.Variable("scores", dtype=np.float32, shape=[1, 1, 1, 4])
    biased_in = gs.Variable("biased_in", dtype=np.float32, shape=[1, 1, 1, 4])
    probs = gs.Variable("probs", dtype=np.float32, shape=[1, 1, 1, 4])
    cur_len = gs.Variable("cur_len", dtype=np.int64, shape=[1, 1, 1, 1])
    identity = gs.Node("Identity", "scores_id", inputs=[scores], outputs=[biased_in])
    softmax = gs.Node("Softmax", "layer/self_attn/Softmax", inputs=[biased_in], outputs=[probs], attrs={"axis": -1})
    g = graph(nodes=[identity, softmax], inputs=[scores, cur_len], outputs=[probs])
    MaskFutureAttentionScores(g, "integration", cur_len=cur_len, max_tokens=4, export_dtype=onnx.TensorProto.FLOAT).transform(softmax)

    score_values = np.array([[[[1, 2, 3, 4]]]], dtype=np.float32)
    actual = run_model(g, {"scores": score_values, "cur_len": np.array([[[[1]]]], dtype=np.int64)})["probs"]
    masked = np.array([1, 2, -1e9, -1e9], dtype=np.float32)
    expected = np.exp(masked - np.max(masked))
    expected = expected / expected.sum()
    np.testing.assert_allclose(actual.reshape(-1), expected, rtol=1e-6, atol=1e-6)


def test_attention_future_mask_advances_for_each_chunk_row():
    scores = gs.Variable("scores", dtype=np.float32, shape=[1, 1, 2, 4])
    biased_in = gs.Variable("biased_in", dtype=np.float32, shape=[1, 1, 2, 4])
    probs = gs.Variable("probs", dtype=np.float32, shape=[1, 1, 2, 4])
    cur_len = gs.Variable("cur_len", dtype=np.int64, shape=[1, 1, 1, 1])
    identity = gs.Node("Identity", "scores_id", inputs=[scores], outputs=[biased_in])
    softmax = gs.Node("Softmax", "layer/self_attn/Softmax", inputs=[biased_in], outputs=[probs], attrs={"axis": -1})
    g = graph(nodes=[identity, softmax], inputs=[scores, cur_len], outputs=[probs])
    MaskFutureAttentionScores(
        g, "integration", cur_len=cur_len, max_tokens=4,
        export_dtype=onnx.TensorProto.FLOAT, chunk_len=2,
    ).transform(softmax)

    score_values = np.array([[[[1, 2, 3, 4], [1, 2, 3, 4]]]], dtype=np.float32)
    actual = run_model(
        g,
        {"scores": score_values, "cur_len": np.array([[[[1]]]], dtype=np.int64)},
    )["probs"]
    assert actual[0, 0, 0, 2] == 0
    assert actual[0, 0, 1, 2] > 0
    assert actual[0, 0, 1, 3] == 0


def _gqa_decode_layer(heads: int, kv_heads: int, max_len: int, head_dim: int) -> gs.Graph:
    """One HF-exported GQA decode layer with the projected Q, K and V as inputs."""
    group = heads // kv_heads
    q = gs.Variable("q", dtype=np.float32, shape=[1, heads, 1, head_dim])
    position_ids = gs.Variable("position_ids", dtype=np.int64, shape=[1, 1])
    inputs, nodes, repeated = [q, position_ids], [], {}
    for role in ("key", "value"):
        past = gs.Variable(f"past_key_values.0.{role}", dtype=np.float32, shape=[1, kv_heads, max_len, head_dim])
        new = gs.Variable(f"new_{role}", dtype=np.float32, shape=[1, kv_heads, 1, head_dim])
        present = gs.Variable(f"present.0.{role}", dtype=np.float32, shape=[1, kv_heads, max_len, head_dim])
        unsqueezed = gs.Variable(f"{role}_unsqueezed", dtype=np.float32)
        expanded = gs.Variable(f"{role}_expanded", dtype=np.float32)
        repeated[role] = gs.Variable(f"{role}_repeated", dtype=np.float32, shape=[1, heads, max_len, head_dim])
        nodes += [
            gs.Node("Concat", f"{role}_concat", inputs=[past, new], outputs=[present], attrs={"axis": -2}),
            gs.Node("Unsqueeze", f"{role}_unsqueeze", inputs=[present, gs.Constant(f"{role}_axes", np.array([2]))],
                    outputs=[unsqueezed]),
            gs.Node("Expand", f"{role}_expand", outputs=[expanded], inputs=[
                unsqueezed, gs.Constant(f"{role}_shape", np.array([1, kv_heads, group, max_len, head_dim]))]),
            gs.Node("Reshape", f"{role}_reshape", outputs=[repeated[role]], inputs=[
                expanded, gs.Constant(f"{role}_heads", np.array([1, heads, max_len, head_dim]))]),
        ]
        inputs += [past, new]
    base = "/model/layers.0/self_attn/"
    # Like real exports, the attention intermediates carry no dtype.
    q_scaled, k_t, k_scaled, scores, probs = (gs.Variable(n) for n in ("q_s", "k_t", "k_s", "s", "p"))
    attn = gs.Variable("attn", dtype=np.float32, shape=[1, heads, 1, head_dim])
    nodes += [
        gs.Node("Mul", "q_scale", inputs=[q, gs.Constant("q_scale_value", np.array(0.5, np.float32))], outputs=[q_scaled]),
        gs.Node("Transpose", "k_transpose", inputs=[repeated["key"]], outputs=[k_t], attrs={"perm": [0, 1, 3, 2]}),
        gs.Node("Mul", "k_scale", inputs=[k_t, gs.Constant("k_scale_value", np.array(0.5, np.float32))], outputs=[k_scaled]),
        gs.Node("MatMul", base + "MatMul", inputs=[q_scaled, k_scaled], outputs=[scores]),
        gs.Node("Softmax", base + "Softmax", inputs=[scores], outputs=[probs], attrs={"axis": -1}),
        gs.Node("MatMul", base + "MatMul_1", inputs=[probs, repeated["value"]], outputs=[attn]),
    ]
    return graph(nodes=nodes, inputs=inputs, outputs=[attn, *(n.outputs[0] for n in nodes if n.op == "Concat")])


def _static_decode_layer(heads: int, kv_heads: int, max_len: int, head_dim: int) -> DecoderGraphEditor:
    editor = DecoderGraphEditor(_gqa_decode_layer(heads, kv_heads, max_len, head_dim), onnx.TensorProto.FLOAT)
    cur_len = editor.graph.layer(
        name="current_len_to_1d", op="Squeeze", inputs=[editor.graph.tensors()["position_ids"], [0]],
        outputs=[gs.Variable("position_ids_squeezed", dtype=np.int64, shape=[1])],
    )[0]
    editor.replace_dynamic_kv_cache(cur_len, max_len).mask_future_attn_scores(cur_len, max_len)
    return editor


def test_group_query_heads_matches_repeated_kv():
    heads, kv_heads, max_len, head_dim = 6, 2, 5, 4
    editor = _static_decode_layer(heads, kv_heads, max_len, head_dim)
    repeated = clone_graph(editor.graph)
    editor.group_query_heads(heads, kv_heads, head_dim)
    assert not [n for n in editor.graph.nodes if n.op == "Expand"]

    rng = np.random.default_rng(1)
    feeds = {
        "q": rng.standard_normal((1, heads, 1, head_dim)).astype(np.float32),
        "new_key": rng.standard_normal((1, kv_heads, 1, head_dim)).astype(np.float32),
        "new_value": rng.standard_normal((1, kv_heads, 1, head_dim)).astype(np.float32),
        "past_key_values.0.key": rng.standard_normal((1, kv_heads, max_len, head_dim)).astype(np.float32),
        "past_key_values.0.value": rng.standard_normal((1, kv_heads, max_len, head_dim)).astype(np.float32),
        "position_ids": np.array([[2]], dtype=np.int64),
    }
    expected, actual = run_model(repeated, feeds), run_model(editor.graph, feeds)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6)


def _attention_layer(style: str, heads: int, kv_heads: int, max_len: int, head_dim: int, chunk: int) -> gs.Graph:
    """One static-capacity attention layer as LFM2.5 ("grouped") or Gemma 3 ("broadcast", one KV head) export it."""
    group = heads // kv_heads
    q = gs.Variable("q", dtype=np.float32, shape=[1, heads, chunk, head_dim])
    position_ids = gs.Variable("position_ids", dtype=np.int64, shape=[1, 1])
    inputs, nodes, cache = [q, position_ids], [], {}
    for role in ("key", "value"):
        past = gs.Variable(f"past_key_values.0.{role}", dtype=np.float32, shape=[1, kv_heads, max_len, head_dim])
        new = gs.Variable(f"new_{role}", dtype=np.float32, shape=[1, kv_heads, chunk, head_dim])
        cache[role] = gs.Variable(f"present.0.{role}", dtype=np.float32, shape=[1, kv_heads, max_len, head_dim])
        nodes.append(gs.Node("Concat", f"{role}_concat", inputs=[past, new], outputs=[cache[role]], attrs={"axis": -2}))
        inputs += [past, new]
    v = {n: gs.Variable(n) for n in ("q_s", "q_g", "k_t", "k_s", "s", "s_rows", "p", "p_rows", "o")}
    attn = gs.Variable("attn", dtype=np.float32, shape=[1, heads, chunk, head_dim])
    scale = gs.Constant("scale", np.array(0.5, np.float32))
    base = "/model/layers.0/self_attn/"
    nodes += [
        gs.Node("Mul", "q_scale", inputs=[q, scale], outputs=[v["q_s"]]),
        gs.Node("Transpose", "k_transpose", inputs=[cache["key"]], outputs=[v["k_t"]], attrs={"perm": [0, 1, 3, 2]}),
    ]
    if style == "broadcast":
        nodes += [
            gs.Node("Mul", "k_scale", inputs=[v["k_t"], scale], outputs=[v["k_s"]]),
            gs.Node("MatMul", base + "MatMul", inputs=[v["q_s"], v["k_s"]], outputs=[v["s"]]),
            gs.Node("Softmax", base + "Softmax", inputs=[v["s"]], outputs=[v["p"]], attrs={"axis": -1}),
            gs.Node("MatMul", base + "MatMul_1", inputs=[v["p"], cache["value"]], outputs=[attn]),
        ]
    else:
        rows = group * chunk
        nodes += [
            gs.Node("Reshape", "q_group", inputs=[v["q_s"], gs.Constant("q_rows", np.array([0, kv_heads, rows, head_dim]))], outputs=[v["q_g"]]),
            gs.Node("MatMul", base + "MatMul", inputs=[v["q_g"], v["k_t"]], outputs=[v["s"]]),
            gs.Node("Reshape", "s_rows", inputs=[v["s"], gs.Constant("s_shape", np.array([0, kv_heads, group, chunk, -1]))], outputs=[v["s_rows"]]),
            gs.Node("Softmax", base + "Softmax", inputs=[v["s_rows"]], outputs=[v["p"]], attrs={"axis": -1}),
            gs.Node("Reshape", "p_rows", inputs=[v["p"], gs.Constant("p_shape", np.array([0, kv_heads, rows, -1]))], outputs=[v["p_rows"]]),
            gs.Node("MatMul", base + "MatMul_1", inputs=[v["p_rows"], cache["value"]], outputs=[v["o"]]),
            gs.Node("Reshape", "ungroup", inputs=[v["o"], gs.Constant("o_shape", np.array([0, heads, chunk, head_dim]))], outputs=[attn]),
        ]
    return graph(nodes=nodes, inputs=inputs, outputs=[attn, cache["key"], cache["value"]])


@pytest.mark.parametrize(
    ("style", "heads", "kv_heads", "chunk"),
    [("hf", 4, 2, 1), ("grouped", 6, 2, 1), ("grouped", 6, 2, 2), ("broadcast", 4, 1, 1), ("broadcast", 4, 1, 3)],
)
@pytest.mark.parametrize("window", [None, 4])
@pytest.mark.parametrize("ring", [False, True])
def test_read_only_kv_cache_matches_blended_cache(style, heads, kv_heads, chunk, window, ring):
    max_len, head_dim = 16, 4
    if style == "hf":
        editor = _static_decode_layer(heads, kv_heads, max_len, head_dim)
    else:
        editor = DecoderGraphEditor(_attention_layer(style, heads, kv_heads, max_len, head_dim, chunk), onnx.TensorProto.FLOAT)
        cur_len = editor.graph.layer(
            name="current_len_to_1d", op="Squeeze", inputs=[editor.graph.tensors()["position_ids"], [0]],
            outputs=[gs.Variable("position_ids_squeezed", dtype=np.int64, shape=[1])],
        )[0]
        editor.apply_edit(ReplaceDynamicKVCache(editor.graph, "test", cur_len=cur_len, max_tokens=max_len, chunk_len=chunk))
        editor.apply_edit(MaskFutureAttentionScores(
            editor.graph, "test", cur_len=cur_len, max_tokens=max_len,
            export_dtype=onnx.TensorProto.FLOAT, chunk_len=chunk,
        ))
    editor.combine_kv_io_tensors([1, kv_heads, max_len, head_dim])
    for index, node in enumerate(editor.graph.nodes):
        node.name = f"anonymous_{index}"
    if style == "hf":
        editor.group_query_heads(heads, kv_heads, head_dim)
    if window is not None:
        editor.apply_edit(MaskFutureAttentionScores(
            editor.graph, "test", editor.graph.tensors()["position_ids_squeezed"], max_len,
            onnx.TensorProto.FLOAT, chunk_len=chunk, sliding_window=window, sliding_layers=frozenset({0}),
        ))
    blended = clone_graph(editor.graph)
    editor.read_only_kv_cache(heads, kv_heads, head_dim, chunk, window, frozenset({0}), ring_buffer=ring)
    read_only = editor.to_onnx()
    assert not [n for n in editor.graph.nodes if n.op == "Where" and n.outputs[0].name.startswith("present")]
    # torq-compile 2.3.0 miscompiles a Where over a constant condition, so the causal mask is a float constant.
    assert not [n for n in editor.graph.nodes if n.op == "Where" and isinstance(n.inputs[0], gs.Constant)]

    rng = np.random.default_rng(0)
    blended_cache = rng.standard_normal((1, 2 * kv_heads, max_len, head_dim)).astype(np.float32)  # stale rows must not leak in
    length = window - 1 if ring and window else max_len
    read_only_cache = blended_cache[:, :, :length].transpose(0, 2, 1, 3).copy()
    for pos in range(0, max_len - chunk + 1, chunk):
        feeds = {
            "q": rng.standard_normal((1, heads, chunk, head_dim)).astype(np.float32),
            "new_key": rng.standard_normal((1, kv_heads, chunk, head_dim)).astype(np.float32),
            "new_value": rng.standard_normal((1, kv_heads, chunk, head_dim)).astype(np.float32),
            "position_ids": np.array([[pos]], dtype=np.int64),
        }
        expected = run_model(blended, {**feeds, "past_key_values.0.key_value": blended_cache})
        actual = run_model(read_only, {**feeds, "past_key_values.0.key_value": read_only_cache})
        np.testing.assert_allclose(actual["attn"], expected["attn"], rtol=1e-5, atol=1e-6)
        assert actual["present.0.key_value"].shape == (1, chunk, 2 * kv_heads, head_dim)
        blended_cache = expected["present.0.key_value"]
        for row in range(chunk):
            read_only_cache[:, (pos + row) % length] = actual["present.0.key_value"][:, row]
    if not (ring and window):
        np.testing.assert_array_equal(read_only_cache, blended_cache.transpose(0, 2, 1, 3))


@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize("position", [0, 3, 4, 15])
@pytest.mark.parametrize("window", [None, 4])
def test_sliding_attention_mask(chunk, position, window):
    length = 16
    scores = gs.Variable("scores", dtype=np.float32, shape=[1, 1, chunk, length])
    position_input = gs.Variable("position", dtype=np.int64, shape=[1])
    nodes, outputs = [], []
    for index in range(3):
        past = gs.Variable(f"past_key_values.{index}.key", dtype=np.float32, shape=[1, 1, length - 1, length])
        present = gs.Variable(f"present.{index}.key", dtype=np.float32, shape=[1, 1, length, length])
        kt = gs.Variable(f"kt{index}", dtype=np.float32, shape=[1, 1, length, length])
        product = gs.Variable(f"product{index}", dtype=np.float32, shape=scores.shape)
        output = gs.Variable(f"output{index}", dtype=np.float32, shape=scores.shape)
        nodes.extend([
            gs.Node("Concat", f"update{index}", inputs=[past, gs.Constant(f"new{index}", np.eye(length, dtype=np.float32)[-1:].reshape(1, 1, 1, length))], outputs=[present], attrs={"axis": -2}),
            gs.Node("Transpose", f"transpose{index}", inputs=[present], outputs=[kt], attrs={"perm": [0, 1, 3, 2]}),
            gs.Node("MatMul", f"matmul{index}", inputs=[scores, kt], outputs=[product]),
            gs.Node("Softmax", f"anonymous{index}", inputs=[product], outputs=[output], attrs={"axis": -1}),
        ])
        outputs.extend([output, present])
    caches = [node.inputs[0] for node in nodes if node.op == "Concat"]
    g = graph(nodes=nodes, inputs=[scores, position_input, *caches], outputs=outputs)
    edit = MaskFutureAttentionScores(g, "test", position_input, length, onnx.TensorProto.FLOAT,
                                     chunk_len=chunk, sliding_window=window, sliding_layers=frozenset({0, 2}))
    for node in [n for n in nodes if n.op == "Softmax"]:
        assert edit.match(node)
        edit.transform(node)
    values = np.random.default_rng(0).normal(size=scores.shape).astype(np.float32)
    result = run_model(g, {"scores": values, "position": np.array([position], dtype=np.int64),
                           **{cache.name: np.eye(length, dtype=np.float32)[:-1].reshape(1, 1, length - 1, length) for cache in caches}})
    q = position + np.arange(chunk)[:, None]
    for index in range(3):
        keep = np.arange(length) <= q
        if window is not None and index != 1:
            keep &= np.arange(length) > q - window
        masked = np.where(keep, values, -1e9)
        expected = np.exp(masked - masked.max(axis=-1, keepdims=True))
        expected /= expected.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(result[f"output{index}"], expected, atol=1e-6)
    masks = [n for n in g.nodes if n.name == "attn_mask_sliding"]
    assert len(masks) == (window is not None)


def test_sliding_attention_rejects_unknown_layer_and_large_chunk():
    from torq.graph_edit.edits.transformer import ReadOnlyKVCache

    g = graph(nodes=[], inputs=[], outputs=[])
    with pytest.raises(ValueError, match="less than sliding_window"):
        ReadOnlyKVCache(g, "test", 4, 1, 4, chunk_len=4, sliding_window=4, sliding_layers=frozenset({0}))
    # Without sliding layers the window bounds nothing.
    ReadOnlyKVCache(g, "test", 4, 1, 4, chunk_len=4, sliding_window=4)
    node = gs.Node("Softmax", "unknown", inputs=[gs.Variable("scores")])
    edit = MaskFutureAttentionScores(g, "test", gs.Variable("position"), 16, onnx.TensorProto.FLOAT, sliding_window=4)
    with pytest.raises(ValueError, match="Cannot determine"):
        edit.transform(node)
