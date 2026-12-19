# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Small decoder exported through the production cache and masking edits."""

import numpy as np
import onnx
import onnx_graphsurgeon as gs

from support.graph_edit import cap_model_for_ort
from torq.graph_edit.edits import DecoderGraphEditor, MaskFutureAttentionScores, ReplaceDynamicKVCache, TakeLastToken


CAPACITY, HEADS, KV_HEADS, DIM, VOCAB = 16, 4, 2, 4, 32


def decoder(chunk_len=None, *, read_only=False, last_token=False):
    sequence = "sequence_length" if chunk_len is None else chunk_len
    ids = gs.Variable("input_ids", dtype=np.int64, shape=[1, sequence])
    position = gs.Variable("position", dtype=np.int64, shape=[1])
    graph = gs.Graph(opset=17, inputs=[ids, position])
    rng = np.random.default_rng(42)

    def op(kind, name, inputs, shape=None, **attrs):
        return graph.layer(name=name, op=kind, inputs=inputs, attrs=attrs,
            outputs=[gs.Variable(name, dtype=np.float32, shape=shape)])[0]

    def weight(name, shape):
        return gs.Constant(name, (rng.standard_normal(shape) * 0.1).astype(np.float32))

    hidden = op("Gather", "embeddings", [weight("embed_weight", (VOCAB, HEADS * DIM)), ids],
                [1, sequence, HEADS * DIM], axis=0)
    for i in range(2):
        prefix = f"layer{i}/"
        projected = {}
        for role, heads in (("q", HEADS), ("key", KV_HEADS), ("value", KV_HEADS)):
            projection = op("MatMul", prefix + role, [hidden, weight(prefix + role + "_weight", (HEADS * DIM, heads * DIM))])
            projection = op("Reshape", prefix + role + "_rows", [projection, np.array([1, -1, heads, DIM], np.int64)])
            # K/V reshapes in exported decoders can lose the input sequence symbol.
            rows = sequence if role == "q" else chunk_len
            projected[role] = op("Transpose", prefix + role + "_heads", [projection], [1, heads, rows, DIM], perm=[0, 2, 1, 3])
        caches = {}
        for role in ("key", "value"):
            past = gs.Variable(f"past_key_values.{i}.{role}", dtype=np.float32, shape=[1, KV_HEADS, CAPACITY, DIM])
            graph.inputs.append(past)
            caches[role] = op("Concat", f"present.{i}.{role}", [past, projected[role]], [1, KV_HEADS, CAPACITY, DIM], axis=-2)
            graph.outputs.append(caches[role])
        query = op("Reshape", prefix + "query_group", [projected["q"], np.array([1, KV_HEADS, -1, DIM], np.int64)])
        query = op("Mul", prefix + "query_scale", [query, np.array(0.5, np.float32)])
        keys = op("Transpose", prefix + "keys_t", [caches["key"]], perm=[0, 1, 3, 2])
        scores = op("MatMul", prefix + "scores", [query, keys])
        # Expose S separately from the query groups for the shared causal mask.
        scores = op("Reshape", prefix + "score_rows", [scores, np.array([1, KV_HEADS, HEADS // KV_HEADS, -1, CAPACITY], np.int64)])
        scores = op("Add", prefix + "source_bias", [scores, np.array(0, np.float32)])
        probs = op("Softmax", prefix + "probs", [scores], axis=-1)
        probs = op("Reshape", prefix + "probs_group", [probs, np.array([1, KV_HEADS, -1, CAPACITY], np.int64)])
        context = op("MatMul", prefix + "context", [probs, caches["value"]])
        context = op("Reshape", prefix + "context_heads", [context, np.array([1, HEADS, -1, DIM], np.int64)])
        context = op("Transpose", prefix + "context_rows", [context], perm=[0, 2, 1, 3])
        context = op("Reshape", prefix + "context_hidden", [context, np.array([1, -1, HEADS * DIM], np.int64)])
        hidden = op("Add", prefix + "residual", [hidden, context])
        ff = op("MatMul", prefix + "ff", [hidden, weight(prefix + "ff_weight", (HEADS * DIM, HEADS * DIM))])
        ff = op("Relu", prefix + "relu", [ff])
        hidden = op("Add", prefix + "ff_residual", [hidden, ff], [1, sequence, HEADS * DIM])
    logits = op("MatMul", "logits", [hidden, weight("lm_head_weight", (HEADS * DIM, VOCAB))], [1, sequence, VOCAB])
    graph.outputs.insert(0, logits)
    editor = DecoderGraphEditor(graph, onnx.TensorProto.FLOAT)
    editor.apply_edit(ReplaceDynamicKVCache(editor.graph, "toy", position, CAPACITY, chunk_len))
    editor.apply_edit(MaskFutureAttentionScores(editor.graph, "toy", position, CAPACITY, onnx.TensorProto.FLOAT, chunk_len))
    editor.combine_kv_io_tensors([1, KV_HEADS, CAPACITY, DIM])
    if read_only:
        editor.read_only_kv_cache(HEADS, KV_HEADS, DIM, chunk_len)
    if last_token:
        editor.apply_edit(TakeLastToken(editor.graph, "toy"))
    return cap_model_for_ort(editor.to_onnx())


def short_conv(chunk_len=None, *, shifted=False):
    """Liquid-style three-row state, including chunks shorter than the history."""
    sequence = "sequence_length" if chunk_len is None else chunk_len
    x = gs.Variable("x", dtype=np.float32, shape=[1, sequence, DIM])
    state = gs.Variable("state", dtype=np.float32, shape=[1, DIM, 3])
    graph = gs.Graph(opset=17, inputs=[x, state])

    def op(kind, name, inputs, shape=None, **attrs):
        return graph.layer(name=name, op=kind, inputs=inputs, attrs=attrs,
            outputs=[gs.Variable(name, dtype=np.float32, shape=shape)])[0]

    projected = op("MatMul", "projection", [x, np.eye(DIM, dtype=np.float32)])
    rows = op("Transpose", "rows", [projected], perm=[0, 2, 1])
    history = op("Concat", "history", [state, rows], axis=-1)
    weights = np.arange(1, DIM * 3 + 1, dtype=np.float32).reshape(DIM, 1, 3) / 16
    convolved = op("Conv", "conv", [history, weights], group=DIM, kernel_shape=[3])
    convolved = op("Slice", "new_rows", [convolved, np.array([1], np.int64),
        np.array([np.iinfo(np.int64).max], np.int64), np.array([-1], np.int64)])
    y = op("Transpose", "y", [convolved], [1, sequence, DIM], perm=[0, 2, 1])
    new_state = op("Slice", "new_state", [history, np.array([-3], np.int64),
        np.array([np.iinfo(np.int64).max], np.int64), np.array([-1], np.int64)], [1, DIM, 3])
    graph.outputs = [y, new_state]
    if shifted:
        from torq.graph_edit.edits import DecomposeDepthwiseConv1D
        edit = DecomposeDepthwiseConv1D(graph, "conv", batch_size=1)
        for node in list(graph.nodes):
            if edit.match(node):
                edit.transform(node)
    graph.cleanup().toposort()
    return cap_model_for_ort(onnx.shape_inference.infer_shapes(gs.export_onnx(graph), strict_mode=True, data_prop=True))
