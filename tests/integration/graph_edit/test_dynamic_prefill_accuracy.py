# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnxruntime as ort
import pytest

from support.dynamic_prefill import CAPACITY, DIM, KV_HEADS, decoder
from torq.utils.ort import make_cpu_session


pytestmark = [pytest.mark.transformer, pytest.mark.ort]


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return make_cpu_session(model.SerializeToString(), sess_options=options)


def step(runner, tokens, position, caches, read_only):
    result = runner.run(None, {"input_ids": np.array([tokens], np.int64),
        "position": np.array([position], np.int64), **caches})
    updated = {}
    for (name, past), new in zip(caches.items(), result[1:]):
        if read_only:
            past = past.copy()
            past[:, :, position:position + len(tokens)] = new
            updated[name] = past
        else:
            updated[name] = new
    return result[0], updated


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("last_token", [False, True])
def test_symbolic_decoder_matches_static_chunks_and_sequential_decode(read_only, last_token):
    model = decoder(read_only=read_only, last_token=last_token)
    symbolic = session(model)
    single = session(decoder(1))
    # There is exactly one input symbol, and positions/cache capacities are static.
    assert {d.dim_param for inp in model.graph.input for d in inp.type.tensor_type.shape.dim if d.dim_param} == {"sequence_length"}
    if read_only:
        for output in model.graph.output[1:]:
            assert output.type.tensor_type.shape.dim[2].dim_param == "sequence_length"
    rng = np.random.default_rng(1)
    shape = (1, 2 * KV_HEADS, CAPACITY, DIM)
    initial = {inp.name: rng.standard_normal(shape).astype(np.float32) for inp in symbolic.get_inputs()[2:]}
    for size in (1, 3, 8):
        static = session(decoder(size, last_token=last_token))
        for position in (0, 2, CAPACITY - size):
            tokens = list(range(size))
            actual, states = step(symbolic, tokens, position, initial, read_only)
            expected, expected_states = step(static, tokens, position, initial, False)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            sequential_states, logits = initial, []
            for i, token in enumerate(tokens):
                out, sequential_states = step(single, [token], position + i, sequential_states, False)
                logits.append(out)
            expected = np.concatenate(logits, axis=1)
            np.testing.assert_allclose(actual, expected[:, -1:] if last_token else expected, rtol=1e-5, atol=1e-6)
            for name in states:
                np.testing.assert_allclose(states[name], expected_states[name], rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(states[name], sequential_states[name], rtol=1e-5, atol=1e-6)
    # Populate one cache using mixed chunk sizes, including a short remainder.
    chunk_states, single_states, position = initial, initial, 0
    for size in (8, 3, 1, 3, 1):
        tokens = list(range(size))
        actual, chunk_states = step(symbolic, tokens, position, chunk_states, read_only)
        for i, token in enumerate(tokens):
            expected, single_states = step(single, [token], position + i, single_states, False)
        np.testing.assert_allclose(actual[:, -1:], expected, rtol=1e-5, atol=1e-6)
        for name in chunk_states:
            np.testing.assert_allclose(chunk_states[name], single_states[name], rtol=1e-5, atol=1e-6)
        position += size


@pytest.mark.parametrize("shifted", [False, True])
def test_symbolic_short_conv_matches_static_and_sequential_with_short_chunks(shifted):
    from support.dynamic_prefill import short_conv

    rng = np.random.default_rng(3)
    state = rng.standard_normal((1, DIM, 3)).astype(np.float32)
    symbolic, single = session(short_conv(shifted=shifted)), session(short_conv(1))
    for size in (1, 2, 3, 8):
        x = rng.standard_normal((1, size, DIM)).astype(np.float32)
        actual, new_state = symbolic.run(None, {"x": x, "state": state})
        expected, static_state = session(short_conv(size)).run(None, {"x": x, "state": state})
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(new_state, static_state)
        sequential_state, outputs = state, []
        for row in range(size):
            y, sequential_state = single.run(None, {"x": x[:, row:row + 1], "state": sequential_state})
            outputs.append(y)
        np.testing.assert_allclose(actual, np.concatenate(outputs, axis=1), rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(new_state, sequential_state)
        state = new_state


def test_symbolic_positions_keep_extent_independent_of_position_values():
    import onnx_graphsurgeon as gs
    from support.graph_edit import graph, run_model
    from torq.graph_edit.edits import ConvertToStaticIndex

    tokens = gs.Variable("tokens", dtype=np.int64, shape=["sequence_length"])
    position = gs.Variable("position", dtype=np.int64, shape=[])
    shape = gs.Variable("shape", dtype=np.int64)
    length = gs.Variable("length", dtype=np.int64, shape=[])
    limit = gs.Variable("limit", dtype=np.int64, shape=[])
    positions = gs.Variable("positions", dtype=np.int64, shape=["sequence_length"])
    nodes = [
        gs.Node("Shape", "token_shape", inputs=[tokens], outputs=[shape]),
        gs.Node("Gather", "token_length", inputs=[shape, gs.Constant("axis", np.array(0, np.int64))], outputs=[length]),
        gs.Node("Add", "limit", inputs=[position, length], outputs=[limit]),
        gs.Node("Range", "positions", inputs=[position, limit, gs.Constant("one", np.array(1, np.int64))], outputs=[positions]),
    ]
    model = graph(nodes=nodes, inputs=[tokens, position], outputs=[positions])
    ConvertToStaticIndex(model, "test", chunk_len=None).transform(nodes[-1])
    # Shape consumer keeps the input live; positions no longer size the Range.
    ranges = [node for node in model.nodes if node.op == "Range" and node.outputs]
    assert len(ranges) == 1
    assert ranges[0].inputs[1] is length
    for size, start in ((1, 0), (3, 11), (8, 257)):
        actual = run_model(model, {"tokens": np.zeros(size, np.int64), "position": np.array(start, np.int64)})
        np.testing.assert_array_equal(actual["positions"], start + np.arange(size))


@pytest.mark.parametrize("style, heads, kv_heads", [("grouped", 6, 2), ("broadcast", 4, 1)])
@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("window", [4, 5])
# Repeated sizes, then mixed ones: chunks larger than the ring, not dividing it, unaligned starts.
@pytest.mark.parametrize("sizes", [(1,), (3,), (8,), (5, 2, 7, 1, 1), (1, 2, 1, 9, 3)])
def test_symbolic_sliding_read_only_cache_matches_sequential_decode(style, heads, kv_heads, ring, window, sizes):
    from itertools import cycle

    from support.graph_edit import run_model
    from torq.graph_edit.edits import DecoderGraphEditor, MaskFutureAttentionScores, ReplaceDynamicKVCache
    from test_transformer_accuracy import _attention_layer
    import onnx
    import onnx_graphsurgeon as gs

    capacity, group = 16, heads // kv_heads
    graph = _attention_layer(style, heads, kv_heads, capacity, 4, 3)
    for inp in graph.inputs:
        if inp.name in ("q", "new_key", "new_value"):
            inp.shape[2] = "sequence_length"
    tensors = graph.tensors()
    if style == "grouped":
        # Preserve grouped row layouts while deriving S from input rows.
        for name, shape in (("q_rows", [0, kv_heads, -1, 4]), ("s_shape", [0, kv_heads, group, -1, capacity]),
                            ("p_shape", [0, kv_heads, -1, capacity]), ("o_shape", [0, heads, -1, 4])):
            tensors[name].values = np.array(shape, dtype=np.int64)
    graph.outputs[0].shape[2] = "sequence_length"
    editor = DecoderGraphEditor(graph, onnx.TensorProto.FLOAT)
    position = editor.graph.layer(name="position", op="Reshape", inputs=[tensors["position_ids"], np.array([1], np.int64)],
                                outputs=[gs.Variable("position", dtype=np.int64, shape=[1])])[0]
    editor.apply_edit(ReplaceDynamicKVCache(editor.graph, "test", position, capacity, None))
    editor.apply_edit(MaskFutureAttentionScores(editor.graph, "test", position, capacity, onnx.TensorProto.FLOAT, None,
                                               window, frozenset({0})))
    editor.combine_kv_io_tensors([1, kv_heads, capacity, 4])
    reference = editor.to_onnx()
    editor.read_only_kv_cache(heads, kv_heads, 4, None, window, frozenset({0}), ring_buffer=ring)
    symbolic = editor.to_onnx()
    rng = np.random.default_rng(9)
    full = rng.normal(size=(1, 2 * kv_heads, capacity, 4)).astype(np.float32)
    length = window - 1 if ring else capacity
    cache = full[:, :, :length].copy()
    pos = 0
    for chunk in cycle(sizes):
        if pos + chunk > capacity:
            break
        feed = {"q": rng.normal(size=(1, heads, chunk, 4)).astype(np.float32),
                "new_key": rng.normal(size=(1, kv_heads, chunk, 4)).astype(np.float32),
                "new_value": rng.normal(size=(1, kv_heads, chunk, 4)).astype(np.float32),
                "position_ids": np.array([[pos]], np.int64)}
        expected = run_model(reference, {**feed, "past_key_values.0.key_value": full})
        actual = run_model(symbolic, {**feed, "past_key_values.0.key_value": cache})
        np.testing.assert_allclose(actual["attn"], expected["attn"], rtol=1e-5, atol=1e-6, err_msg=f"pos={pos} chunk={chunk}")
        full = expected["present.0.key_value"]
        new = actual["present.0.key_value"]
        for row in range(chunk):
            cache[:, :, (pos + row) % length] = new[:, :, row]
        pos += chunk


def test_embedding_extraction_keeps_shape_consumers_without_token_ids():
    import onnx_graphsurgeon as gs
    from support.graph_edit import graph, run_model
    from torq.graph_edit.edits import ExtractConstantLUT

    ids = gs.Variable("input_ids", dtype=np.int64, shape=[1, "sequence_length"])
    embeddings = gs.Variable("embedding", dtype=np.float32, shape=[1, "sequence_length", 4])
    shape = gs.Variable("ids_shape", dtype=np.int64, shape=[2])
    gather = gs.Node("Gather", "embedding", inputs=[gs.Constant("table", np.eye(4, dtype=np.float32)), ids], outputs=[embeddings])
    shape_node = gs.Node("Shape", "shape", inputs=[ids], outputs=[shape])
    g = graph(nodes=[gather, shape_node], inputs=[ids], outputs=[embeddings, shape])
    ExtractConstantLUT(g, "test", (4, 4), None, "token_embedding").transform(gather)
    g.cleanup(remove_unused_graph_inputs=True).toposort()
    assert [inp.name for inp in g.inputs] == ["token_embedding"]
    for size in (1, 3, 8):
        actual = run_model(g, {"token_embedding": np.zeros((1, size, 4), np.float32)})
        np.testing.assert_array_equal(actual["ids_shape"], [1, size])


def test_symbolic_group_query_heads_matches_repeated_kv():
    import onnx
    import onnx_graphsurgeon as gs
    from support.graph_edit import clone_graph, run_model
    from torq.graph_edit.edits import DecoderGraphEditor
    from test_transformer_accuracy import _gqa_decode_layer

    g = _gqa_decode_layer(4, 2, 16, 4)
    for inp in g.inputs:
        if inp.name in ("q", "new_key", "new_value"):
            inp.shape[2] = "sequence_length"
    g.outputs[0].shape[2] = "sequence_length"
    ids = gs.Variable("input_ids", dtype=np.int64, shape=[1, "sequence_length"])
    g.inputs.append(ids)
    g.outputs.append(ids)
    editor = DecoderGraphEditor(g, onnx.TensorProto.FLOAT)
    position = g.layer(name="position", op="Reshape", inputs=[g.tensors()["position_ids"], np.array([1], np.int64)],
                       outputs=[gs.Variable("position", dtype=np.int64, shape=[1])])[0]
    editor.replace_dynamic_kv_cache(position, 16, None).mask_future_attn_scores(position, 16, None)
    before = clone_graph(editor.graph)
    editor.group_query_heads(4, 2, 4, None)
    rng = np.random.default_rng(24)
    for size in (1, 3, 8):
        feeds = {"input_ids": np.zeros((1, size), np.int64), "position_ids": np.array([[2]], np.int64)}
        for inp in before.inputs:
            if inp.name not in feeds:
                shape = [size if d == "sequence_length" else d for d in inp.shape]
                feeds[inp.name] = rng.normal(size=shape).astype(np.float32)
        expected, actual = run_model(before, feeds), run_model(editor.graph, feeds)
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6)


def test_symbolic_long_context_rotary_tables_preserve_positions():
    import onnx
    import onnx_graphsurgeon as gs
    from support.graph_edit import clone_graph, graph, run_model
    from torq.graph_edit.edits import PrecomputeRotaryTables

    positions = gs.Variable("positions", dtype=np.int64, shape=[1, "sequence_length"])
    floats = gs.Variable("floats", dtype=np.float32, shape=[1, "sequence_length"])
    expanded = gs.Variable("expanded", dtype=np.float32, shape=[1, "sequence_length", 1])
    angles = gs.Variable("angles", dtype=np.float32, shape=[1, "sequence_length", 4])
    output = gs.Variable("cos", dtype=np.float32, shape=[1, "sequence_length", 4])
    cosine = gs.Node("Cos", "cos", inputs=[angles], outputs=[output])
    g = graph(inputs=[positions], outputs=[output], nodes=[
        gs.Node("Cast", "float", attrs={"to": onnx.TensorProto.FLOAT}, inputs=[positions], outputs=[floats]),
        gs.Node("Unsqueeze", "rows", inputs=[floats, gs.Constant("axis", np.array([2], np.int64))], outputs=[expanded]),
        gs.Node("Mul", "angles", inputs=[expanded, gs.Constant("frequencies", np.array([1, .1, .01, .001], np.float32))], outputs=[angles]),
        cosine,
    ])
    before = clone_graph(g)
    edit = PrecomputeRotaryTables(g, "test", 1024)
    edit.transform(cosine)
    assert not cosine.outputs
    for size, start in ((1, 257), (3, 511), (8, 1016)):
        values = np.arange(start, start + size, dtype=np.int64)[None, :]
        np.testing.assert_allclose(run_model(g, {"positions": values})["cos"],
                                   run_model(before, {"positions": values})["cos"], rtol=2e-5, atol=2e-5)
