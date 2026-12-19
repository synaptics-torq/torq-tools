# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

from collections import defaultdict
from dataclasses import dataclass
import math
import re

import numpy as np
import onnx
import onnx_graphsurgeon as gs

from ...utils.ort import make_cpu_session
from ..onnx import OnnxGraphEdit, replace_node, rewire_consumers
from ._helpers import _const_array, _const_int_list


def _cache_input(graph: gs.Graph, tensor: gs.Tensor) -> gs.Tensor | None:
    """Unwrap a cache view to its graph input."""
    while tensor.inputs and tensor.inputs[0].op in ("Slice", "Cast", "Identity"):
        tensor = tensor.inputs[0].inputs[0]
    return tensor if any(tensor is inp for inp in graph.inputs) else None


def _attention_cache(graph: gs.Graph, softmax: gs.Node) -> gs.Tensor | None:
    """Find the past input of the cache update read by an attention Softmax."""
    def unscale(tensor):
        producer = tensor.inputs[0] if tensor.inputs else None
        if producer is not None and producer.op in ("Mul", "Div"):
            for i in (1, 0) if producer.op == "Mul" else (1,):
                scale = producer.inputs[i]
                scalar = scale.shape is not None and all(d == 1 for d in scale.shape)
                if scale.shape is None:
                    values = _const_array(scale)
                    scalar = values is not None and values.size == 1
                if scalar:
                    return producer.inputs[1 - i]
        return None

    tensor = softmax.inputs[0]
    while tensor.inputs:
        node = tensor.inputs[0]
        if node.op in ("Add", "Reshape", "Cast"):
            tensor = node.inputs[0]
        elif (scaled := unscale(tensor)) is not None:
            tensor = scaled
        else:
            break
    scores = _producer(tensor, "MatMul")
    if scores is None:
        return None
    # Optimized exports may transpose the score product, putting K first.
    for tensor in reversed(scores.inputs):
        while tensor.inputs:
            node = tensor.inputs[0]
            if node.op in ("Transpose", "Reshape", "Unsqueeze", "Squeeze", "Expand", "Cast"):
                tensor = node.inputs[0]
            elif (scaled := unscale(tensor)) is not None:
                tensor = scaled
            elif node.op in ("Where", "Concat"):
                if node.op == "Concat" and node.attrs.get("axis") not in (-2, 2):
                    break
                # The update must also supply a graph cache output (possibly
                # through the combined-KV Concat), excluding cross-attention.
                output = node.outputs[0]
                exposed = any(output is out for out in graph.outputs) or any(
                    user.op == "Concat" and any(out is user.outputs[0] for out in graph.outputs)
                    for user in output.outputs
                )
                if exposed:
                    past = node.inputs[2 if node.op == "Where" else 0]
                    if (cache := _cache_input(graph, past)) is not None:
                        return cache
                break
            else:
                break
    return None


def _is_sliding_layer(cache: gs.Tensor | None, window: int | None, layers: frozenset[int]) -> bool:
    if window is None:
        return False
    match = re.fullmatch(r"past_key_values\.(\d+)\.(?:key|value|key_value)", cache.name if cache is not None else "")
    if match is None:
        raise ValueError(f"Cannot determine attention layer from cache {cache!r}")
    return int(match[1]) in layers


def residual_layer_boundaries(graph: gs.Graph, num_layers: int) -> list[gs.Tensor]:
    """Follow the two residual additions per decoder layer through IO casts."""
    stream = next((inp for inp in graph.inputs if inp.name in ("token_embedding", "inputs_embeds")), None)
    if stream is None:
        embedding = next((node for node in graph.nodes if node.op == "Gather"
                          and len(node.inputs) == 2 and node.inputs[1].name == "input_ids"), None)
        stream = embedding.outputs[0] if embedding is not None else None
    if stream is None:
        raise ValueError("Cannot find decoder embedding input")
    boundaries = []
    for step in range(2 * num_layers):
        views, additions = [stream], {}
        for view in views:
            for user in view.outputs:
                if user.op in ("Cast", "Identity"):
                    if not any(user.outputs[0] is seen for seen in views):
                        views.append(user.outputs[0])
                elif user.op == "Add" and sum(inp is view for inp in user.inputs) == 1:
                    additions[id(user)] = user
        if len(additions) != 1:
            raise ValueError(f"Expected one residual Add at step {step}, found {len(additions)}")
        stream = next(iter(additions.values())).outputs[0]
        if step % 2:
            boundaries.append(stream)
    return boundaries


def _sequence_offsets(graph: gs.Graph, tensor: gs.Tensor, name: str, axis: int = -2):
    """Length and zero-based offsets of a tensor's penultimate (sequence) axis."""
    shape = graph.layer(name=name + "_shape", op="Shape", inputs=[tensor],
        outputs=[gs.Variable(name + "_shape", dtype=np.int64)])[0]
    length = graph.layer(name=name + "_length", op="Gather",
        inputs=[shape, np.array(axis, dtype=np.int64)], attrs={"axis": 0},
        outputs=[gs.Variable(name + "_length", dtype=np.int64, shape=[])])[0]
    offsets = graph.layer(name=name + "_offsets", op="Range",
        inputs=[np.array(0, dtype=np.int64), length, np.array(1, dtype=np.int64)],
        outputs=[gs.Variable(name + "_offsets", dtype=np.int64, shape=[None])])[0]
    return length, offsets


@dataclass
class ReplaceDynamicKVCache(OnnxGraphEdit):
    """
    Replace dynamic key-value cache updates with a static in-place blend.

    `cache[i] = new_value if i == cur_len else cache[i]`

    Args:
        cur_len (gs.Variable): Graph input to represent current sequence length
        max_tokens (int): Maximum sequence length
        chunk_len (int | None): Number of consecutive cache rows, or None to derive it from new rows

    Raises:
        ValueError: If Concat node doesn't have expected attributes

    Notes:
        - Builds a mask that is true for the current position
        - Blends the new cache value into the existing cache using the mask
        - Disconnects old Concat node from the graph
        - Optimizers may CSE-deduplicate identical masks into one shared tensor
    """

    cur_len: gs.Variable
    max_tokens: int
    chunk_len: int | None = 1

    def __post_init__(self):
        if self.max_tokens < 1 or (self.chunk_len is not None and not 1 <= self.chunk_len <= self.max_tokens):
            raise ValueError("chunk_len must be between 1 and max_tokens")
        self.output_names = {o.name for o in self.graph.outputs}
        return super().__post_init__()

    def match(self, node: gs.Node) -> bool:
        return (
            node.op == "Concat"
            and node.attrs.get("axis") == -2
            and node.outputs[0].name in self.output_names
        )

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Concat")
        cache_output = node.outputs[0].name
        if node.attrs["axis"] != -2:
            raise ValueError(
                f"Static KV Cache: '{node.name}' expected Concat axis to be -2, got {node.attrs['axis']}"
            )
        if len(node.inputs) != 2:
            raise ValueError(
                f"Static KV Cache: '{node.name}' expected Concat node to have 2 inputs, got {len(node.inputs)}"
            )

        past_cache_vals, new_cache_val = node.inputs
        output = node.outputs[0]
        dtype = new_cache_val.dtype or output.dtype or past_cache_vals.dtype

        mask_shape = [1, 1, self.max_tokens, 1]
        if not (time_ids := self.graph.tensors().get("time_ids")):
            time_ids = gs.Constant(
                "time_ids", np.arange(self.max_tokens, dtype=np.int64).reshape(*mask_shape)
            )
        if self.chunk_len == 1:
            mask = self.graph.layer(
                name=output.name + "_update_mask",
                op="Equal",
                inputs=[time_ids, self.cur_len],
                outputs=[
                    gs.Variable(
                        f"{output.name}_mask_eq", dtype=onnx.TensorProto.BOOL, shape=mask_shape
                    )
                ],
            )[0]
            placed_cache = new_cache_val
        else:
            if self.chunk_len is None:
                chunk_length, offsets = _sequence_offsets(self.graph, new_cache_val, output.name + "_chunk")
                chunk_offsets = self.graph.layer(name=output.name + "_chunk_offsets_4d", op="Reshape",
                    inputs=[offsets, np.array([1, 1, 1, -1], dtype=np.int64)],
                    outputs=[gs.Variable(output.name + "_chunk_offsets_4d", dtype=np.int64, shape=[1, 1, 1, None])])[0]
            else:
                chunk_length = gs.Constant(output.name + "_chunk_len", np.asarray([self.chunk_len], dtype=np.int64))
                chunk_offsets = gs.Constant(
                    output.name + "_chunk_offsets",
                    np.arange(self.chunk_len, dtype=np.int64).reshape(1, 1, 1, self.chunk_len),
                )
            chunk_positions = self.graph.layer(
                name=output.name + "_chunk_positions",
                op="Add",
                inputs=[self.cur_len, chunk_offsets],
                outputs=[gs.Variable(
                    output.name + "_chunk_position_values",
                    dtype=np.int64,
                    shape=[1, 1, 1, self.chunk_len],
                )],
            )[0]
            scatter_mask = self.graph.layer(
                name=output.name + "_scatter_mask",
                op="Equal",
                inputs=[time_ids, chunk_positions],
                outputs=[gs.Variable(
                    output.name + "_scatter_mask_bool",
                    dtype=onnx.TensorProto.BOOL,
                    shape=[1, 1, self.max_tokens, self.chunk_len],
                )],
            )[0]
            scatter_weights = self.graph.layer(
                name=output.name + "_scatter_weights",
                op="Where",
                inputs=[
                    scatter_mask,
                    gs.Constant(
                        output.name + "_scatter_one",
                        np.asarray(1, dtype=np.dtype(dtype)),
                    ),
                    gs.Constant(
                        output.name + "_scatter_zero",
                        np.asarray(0, dtype=np.dtype(dtype)),
                    ),
                ],
                outputs=[gs.Variable(
                    output.name + "_scatter_weights_float",
                    dtype=dtype,
                    shape=[1, 1, self.max_tokens, self.chunk_len],
                )],
            )[0]
            placed_cache = self.graph.layer(
                name=output.name + "_place_new_kv",
                op="MatMul",
                inputs=[scatter_weights, new_cache_val],
                outputs=[gs.Variable(
                    output.name + "_placed_new",
                    dtype=dtype,
                    shape=list(past_cache_vals.shape),
                )],
            )[0]
            chunk_end = self.graph.layer(
                name=output.name + "_chunk_end",
                op="Add",
                inputs=[
                    self.cur_len,
                    chunk_length,
                ],
                outputs=[gs.Variable(output.name + "_chunk_end_value", dtype=np.int64, shape=[1])],
            )[0]
            at_or_after_start = self.graph.layer(
                name=output.name + "_at_or_after_start",
                op="GreaterOrEqual",
                inputs=[time_ids, self.cur_len],
                outputs=[gs.Variable(output.name + "_ge_start", dtype=onnx.TensorProto.BOOL, shape=mask_shape)],
            )[0]
            before_end = self.graph.layer(
                name=output.name + "_before_end",
                op="Less",
                inputs=[time_ids, chunk_end],
                outputs=[gs.Variable(output.name + "_lt_end", dtype=onnx.TensorProto.BOOL, shape=mask_shape)],
            )[0]
            mask = self.graph.layer(
                name=output.name + "_update_mask",
                op="And",
                inputs=[at_or_after_start, before_end],
                outputs=[gs.Variable(output.name + "_mask_range", dtype=onnx.TensorProto.BOOL, shape=mask_shape)],
            )[0]

        # blend new value into cache using the mask
        self.graph.layer(
            name=output.name + "_blend_kv",
            op="Where",
            inputs=[mask, placed_cache, past_cache_vals],
            outputs=[output],
        )

        # disconnect Concat node
        node.inputs.clear()
        node.outputs.clear()

        self._logger.debug("Added static KV cache for output '%s'", cache_output)

@dataclass
class MaskFutureAttentionScores(OnnxGraphEdit):
    """
    Add causal masking to attention scores to prevent attending to future tokens.

    Enforces left-to-right causality by assigning a large negative value to positions > `cur_len`, thereby blocking future positions.

    Args:
        cur_len (gs.Variable): Graph input to represent current sequence length
        max_tokens (int): Maximum number of tokens in sequence
        export_dtype (onnx.TensorProto.DataType): ONNX export data type for tensors

    Raises:
        ValueError: If Softmax producer is not the expected op

    Notes:
        - Creates a mask that is only true for positions <= cur_len
        - Rewires the attention score producer to use this mask
        - Optimizers may CSE-deduplicate identical masks into one shared tensor

    Args (extra):
        chunk_len (int | None): Number of query rows, or None to derive it from scores
    """

    cur_len: gs.Variable
    max_tokens: int
    export_dtype: onnx.TensorProto.DataType
    chunk_len: int | None = 1
    sliding_window: int | None = None
    sliding_layers: frozenset[int] = frozenset()

    def __post_init__(self):
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        if self.export_dtype not in onnx.TensorProto.DataType.values():
            raise RuntimeError(f"A valid export dtype is required for this edit, received {type(self.export_dtype)}")
        if self.max_tokens < 1 or (self.chunk_len is not None and not 1 <= self.chunk_len <= self.max_tokens):
            raise ValueError("chunk_len must be between 1 and max_tokens")
        return super().__post_init__()

    def match(self, node: gs.Node) -> bool:
        return node.op == "Softmax" and bool(node.inputs) and _attention_cache(self.graph, node) is not None

    def transform(self, node: gs.Node):
        if not self.export_dtype:
            raise RuntimeError("ONNX export dtype is requried for this graph edit, provide via `export_dtype`")

        self._check_node_op(node, "Softmax")

        score_consumers = list(node.inputs[0].outputs)
        sliding = _is_sliding_layer(_attention_cache(self.graph, node), self.sliding_window, self.sliding_layers)

        # create bool mask where positions > cur_len are effectively blocked
        # by being set to a large negative value
        mask_shape = [1, 1, 1, self.max_tokens]
        if not (time_axis := self.graph.tensors().get("time_axis")):
            time_axis = gs.Constant(
                "time_axis", np.arange(self.max_tokens, dtype=np.int64).reshape(*mask_shape)
            )
        if not (attn_mask_keep := self.graph.tensors().get("attn_mask_keep")):
            attn_mask_keep = gs.Constant(
                "attn_mask_keep", np.asarray(0.0, dtype=np.float32),
                export_dtype=self.export_dtype
            )
        if not (attn_mask_block := self.graph.tensors().get("attn_mask_block")):
            max_float = -65504 if self.export_dtype == onnx.TensorProto.FLOAT16 else -1e9
            attn_mask_block = gs.Constant(
                "attn_mask_block", np.asarray(max_float, dtype=np.float32),
                export_dtype=self.export_dtype
            )
        query_positions = self.cur_len
        if self.chunk_len is None or self.chunk_len > 1:
            if self.chunk_len is None:
                tokens = next((inp for inp in self.graph.inputs if inp.name in ("input_ids", "token_embedding", "inputs_embeds")), None)
                shape_source = tokens if tokens is not None else (node.i().inputs[0] if node.i().op == "Add" else node.inputs[0])
                _, offsets = _sequence_offsets(self.graph, shape_source, node.name + "_query", axis=1 if tokens is not None else -2)
                offsets = self.graph.layer(name=node.name + "_query_offsets_4d", op="Reshape",
                    inputs=[offsets, np.array([1, 1, -1, 1], dtype=np.int64)],
                    outputs=[gs.Variable(node.name + "_query_offsets_4d", dtype=np.int64, shape=[1, 1, None, 1])])[0]
            else:
                offsets = gs.Constant(
                    node.name + "_query_offsets",
                    np.arange(self.chunk_len, dtype=np.int64).reshape(1, 1, self.chunk_len, 1),
                )
            query_positions = self.graph.layer(
                name=node.name + "_query_positions",
                op="Add",
                inputs=[
                    self.cur_len,
                    offsets,
                ],
                outputs=[gs.Variable(
                    node.name + "_query_position_values",
                    dtype=np.int64,
                    shape=[1, 1, self.chunk_len, 1],
                )],
            )[0]
            mask_shape = [1, 1, self.chunk_len, self.max_tokens]

        mask_lte = self.graph.layer(
            name=node.name + "_lte_cur_len",
            op="LessOrEqual",
            inputs=[time_axis, query_positions],
            outputs=[
                gs.Variable(
                    node.name + "_less", dtype=onnx.TensorProto.BOOL, shape=mask_shape
                )
            ],
        )[0]
        if sliding:
            tensors = self.graph.tensors()
            mask = tensors.get("attn_mask_sliding")
            if mask is None:
                lower = self.graph.layer(
                    name="attn_window_lower", op="Sub",
                    inputs=[query_positions, gs.Constant("attn_window", np.array(self.sliding_window, dtype=np.int64))],
                    outputs=[gs.Variable("attn_window_lower", dtype=np.int64, shape=query_positions.shape)],
                )[0]
                recent = self.graph.layer(
                    name="attn_window_recent", op="Greater", inputs=[time_axis, lower],
                    outputs=[gs.Variable("attn_window_recent", dtype=np.bool_, shape=mask_shape)],
                )[0]
                within = self.graph.layer(
                    name="attn_window_causal", op="And", inputs=[mask_lte, recent],
                    outputs=[gs.Variable("attn_window_causal", dtype=np.bool_, shape=mask_shape)],
                )[0]
                mask = self.graph.layer(
                    name="attn_mask_sliding", op="Where", inputs=[within, attn_mask_keep, attn_mask_block],
                    outputs=[gs.Variable("attn_mask_sliding", dtype=node.inputs[0].dtype or self.export_dtype, shape=mask_shape)],
                )[0]
        else:
            mask = self.graph.layer(
                name=node.name + "_mask_attn",
                op="Where",
                inputs=[mask_lte, attn_mask_keep, attn_mask_block],
                outputs=[
                    gs.Variable(node.name + "_where",
                                dtype=node.inputs[0].dtype or self.export_dtype,
                                shape=mask_shape)
                ],
            )[0]

        # rewire producer node to use mask
        producer_node: gs.Node = node.i()
        if producer_node.op != "Add":
            producer_output: gs.Variable = node.inputs[0]
            add_output: gs.Variable = self.graph.layer(
                name=node.name + "_bias_add",
                op="Add",
                inputs=[node.inputs[0], mask],
                outputs=[
                    gs.Variable(node.name + "_biased", dtype=producer_output.dtype, shape=producer_output.shape)
                ],
            )[0]
            rewire_consumers(score_consumers, producer_output, add_output)
        else:
            producer_node.inputs[1] = mask

        self._logger.debug("Added causal attention mask to scores at node '%s'", producer_node.name)

@dataclass
class AddCurrLenInput(OnnxGraphEdit):
    """
    Replace dynamic sequence length computation with runtime model input.

    Removes the Shape->Gather runtime-calculated sequence length and replaces it with the model input `cur_len`.

    Args:
        cur_len (gs.Variable): Graph input to represent current sequence length

    Raises:
        ValueError: If Shape consumer is not a `Gather` op

    Notes:
        - Replaces `Shape(past_key_values) -> Gather(i=2)` with `cur_len`
        - Disconnects original Shape and Gather nodes
    """

    cur_len: gs.Variable

    def _gathers(self, node: gs.Node):
        if node.op != "Shape" or not node.inputs or node.attrs.get("start", 0) != 0 or "end" in node.attrs:
            return []
        cache = node.inputs[0]
        if cache.shape is None or len(cache.shape) != 4 or not any(cache is inp for inp in self.graph.inputs):
            return []
        updates = [user for user in cache.outputs if (
            user.op == "Concat" and user.attrs.get("axis") in (-2, 2) and user.inputs[0] is cache
        ) or (user.op == "Where" and len(user.inputs) == 3 and user.inputs[2] is cache)]
        if not any(any(update.outputs[0] is out for out in self.graph.outputs) for update in updates):
            return []
        return [user for user in node.outputs[0].outputs
                if user.op == "Gather" and user.attrs.get("axis", 0) == 0
                and _const_int_list(user.inputs[1]) == [2]]

    def match(self, node: gs.Node) -> bool:
        return bool(self._gathers(node))

    def transform(self, node: gs.Node):
        for gather in self._gathers(node):
            output = gather.outputs[0]
            rewire_consumers(list(output.outputs), output, self.cur_len)
            self.graph.outputs = [self.cur_len if out is output else out for out in self.graph.outputs]
            gather.outputs.clear()
        self._logger.debug("Replaced dynamic sequence length at '%s'", node.name)


@dataclass
class ConvertToStaticIndex(OnnxGraphEdit):
    """
    Convert dynamic Range-based indexing to static indexing if `index = Range(start, start + 1, 1)`.

    Replaces a runtime-sized range with a fixed-shape position vector.

    Args:
        chunk_len (int | None): Fixed vector length, or None to preserve the shape-derived length

    Raises:
        ValueError: If Range limit is not produced by an `Add` op
        ValueError: If Range start and limit don't share a common producer

    Notes:
        - For one token, directly connects Range start to consumers
        - For a token chunk, connects consumers to start plus constant offsets
        - Disconnects Range node from the graph
    """

    chunk_len: int | None = 1

    def __post_init__(self):
        if self.chunk_len is not None and self.chunk_len < 1:
            raise ValueError("chunk_len must be positive")
        return super().__post_init__()

    def match(self, node: gs.Node) -> bool:
        return (
            node.op == "Range"
            and node.i(1).op == "Add"
            and any(inp is node.inputs[0] for inp in node.i(1).inputs)
        )

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Range")
        start = node.inputs[0]
        limit_prod = node.i(1)
        if limit_prod.op != "Add":
            raise ValueError(
                f"Expected Add node for limit, got {limit_prod.op} for dynamic range replacement"
            )
        if not any(inp is start for inp in limit_prod.inputs):
            raise ValueError(
                f"Range node and limit node must have common producer for dynamic range replacement"
            )
        range_out: gs.Variable = node.outputs[0]
        replacement = start
        if self.chunk_len is None:
            # Range(position, position + S) has a value-dependent extent. Keep
            # its size on the shape path and apply position only to its values.
            length = next(inp for inp in limit_prod.inputs if inp is not start)
            offsets = self.graph.layer(name=node.name + "_sequence_offsets", op="Range",
                inputs=[np.array(0, dtype=np.int64), length, node.inputs[2]],
                outputs=[gs.Variable(range_out.name + "_offsets", dtype=np.int64, shape=range_out.shape)])[0]
            replacement = self.graph.layer(name=node.name + "_sequence_positions", op="Add",
                inputs=[start, offsets],
                outputs=[range_out])[0]
        elif self.chunk_len > 1:
            replacement = self.graph.layer(
                name=node.name + "_static_positions",
                op="Add",
                inputs=[
                    start,
                    gs.Constant(
                        node.name + "_offsets",
                        np.arange(self.chunk_len, dtype=np.int64),
                    ),
                ],
                outputs=[gs.Variable(
                    range_out.name + "_static",
                    dtype=np.int64,
                    shape=[self.chunk_len],
                )],
            )[0]
        consumers: list[gs.Node] = list(range_out.outputs)
        for consumer in consumers:
            for i, inp in enumerate(consumer.inputs):
                if inp is range_out:
                    consumer.inputs[i] = replacement

        # disconnect Range node
        node.inputs.clear()
        node.outputs.clear()

        self._logger.debug("Replaced dynamic range index for node '%s'", node.name)

@dataclass
class RetargetCrossAttnKeyLayout(OnnxGraphEdit):
    """
    Remove the redundant cross-attention key-cache transpose round-trip
    shared between the encoder (cache producer) and decoder (cache consumer).

    The cross-attn key cache is produced (in the encoder, or in
    ``gen_encoder_cache`` when the cache is not folded) as
    ``Reshape -> Transpose(perm=[0,2,1,3])`` yielding ``[B, H, L, D]``, then
    re-transposed in the decoder via ``Transpose(perm=[0,1,3,2])`` to
    ``[B, H, D, L]`` for the Q.K^T score MatMul. Those two transposes compose
    to a single ``[B, L, H, D] -> [B, H, D, L]`` permutation, so the cache can
    simply be carried in ``[B, H, D, L]`` end to end.

    The edit infers its role from the graph it is applied to:

    * Producer side (the key tensor is a graph **output**): rewrite the
      feeding Transpose's perm ``[0,2,1,3] -> [0,2,3,1]`` so it emits
      ``[B, H, D, L]`` directly, and swap the last two dims of the output.
    * Consumer side (the key tensor is a graph **input**): drop the
      ``perm=[0,1,3,2]`` Transpose and swap the last two dims of the input so
      the cache feeds the score MatMul directly.

    Net effect: one Transpose removed per layer from the autoregressive
    decoder at no added cost in the encoder. Values are deliberately left in
    ``[B, H, L, D]`` (they feed the score.V MatMul as-is), so keys and values
    no longer share a layout -- this is incompatible with combined key/value
    cache I/O and must be gated on individual KV I/O.
    """

    key_tensor_re: str | re.Pattern = r"\.encoder\.key$"
    producer_perm: tuple[int, ...] = (0, 2, 1, 3)
    consumer_perm: tuple[int, ...] = (0, 1, 3, 2)
    retargeted_perm: tuple[int, ...] = (0, 2, 3, 1)

    def __post_init__(self):
        if isinstance(self.key_tensor_re, str):
            self.key_tensor_re = re.compile(self.key_tensor_re)
        self._output_names = {o.name for o in self.graph.outputs}
        self._input_names = {i.name for i in self.graph.inputs}
        super().__post_init__()
        self.requires_shape_inference = True

    @staticmethod
    def _static_perm(node: gs.Node) -> tuple[int, ...] | None:
        perm = node.attrs.get("perm", None)
        if perm is None:
            return None
        return tuple(int(p) for p in perm)

    def match(self, node: gs.Node) -> bool:
        if node.op != "Transpose" or not node.inputs or not node.outputs:
            return False
        perm = self._static_perm(node)
        if perm is None:
            return False
        out, inp = node.outputs[0], node.inputs[0]
        # Producer side: this Transpose feeds a graph output named *.encoder.key
        if (
            perm == self.producer_perm
            and out.name in self._output_names
            and self.key_tensor_re.search(out.name)
        ):
            inp_shape = getattr(inp, "shape", None)
            if inp_shape is None or not all(isinstance(d, (int, np.integer)) for d in inp_shape):
                self._logger.warning(
                    "Skipping cross-attn key producer '%s': non-static input shape %s",
                    node.name, inp_shape
                )
                return False
            return True
        # Consumer side: this Transpose reads a graph input named *.encoder.key
        if (
            perm == self.consumer_perm
            and inp.name in self._input_names
            and self.key_tensor_re.search(inp.name)
        ):
            # Only safe to drop if the input feeds this Transpose alone; any
            # other consumer would still expect the original [B, H, L, D].
            if len(inp.outputs) != 1:
                self._logger.warning(
                    "Skipping cross-attn key consumer '%s': input '%s' has %d consumers",
                    node.name, inp.name, len(inp.outputs)
                )
                return False
            inp_shape = getattr(inp, "shape", None)
            if inp_shape is None or not all(isinstance(d, (int, np.integer)) for d in inp_shape):
                self._logger.warning(
                    "Skipping cross-attn key consumer '%s': non-static input shape %s",
                    node.name, inp_shape
                )
                return False
            return True
        return False

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Transpose")
        if self._static_perm(node) == self.producer_perm:
            self._retarget_producer(node)
        else:
            self._drop_consumer(node)

    def _retarget_producer(self, node: gs.Node):
        out = node.outputs[0]
        inp_shape = [int(d) for d in node.inputs[0].shape]
        old_out_shape = list(out.shape) if out.shape is not None else None
        node.attrs["perm"] = list(self.retargeted_perm)
        out.shape = [inp_shape[p] for p in self.retargeted_perm]
        self._logger.debug(
            "Retargeted cross-attn key producer '%s': perm %s -> %s, output %s -> %s",
            node.name, list(self.producer_perm), list(self.retargeted_perm),
            old_out_shape, out.shape
        )

    def _drop_consumer(self, node: gs.Node):
        inp = node.inputs[0]
        out = node.outputs[0]
        old_inp_shape = [int(d) for d in inp.shape]
        consumers: list[gs.Node] = list(out.outputs)
        # The graph input now carries the already-transposed [B, H, D, L] layout.
        inp.shape = [old_inp_shape[p] for p in self.consumer_perm]
        rewire_consumers(consumers, out, inp)
        node.inputs.clear()
        node.outputs.clear()
        self._logger.debug(
            "Dropped cross-attn key consumer Transpose '%s'; input '%s' %s -> %s",
            node.name, inp.name, old_inp_shape, inp.shape
        )

@dataclass
class CollapseGQABroadcast(OnnxGraphEdit):
    """
    Collapse Unsqueeze → Expand → Reshape GQA head broadcast into a single Expand.

    In GQA attention, KV tensors ``[B, H_kv, S, D]`` are broadcast to match Q heads
    via ``Unsqueeze(axis) → Expand → Reshape → [B, H_q, S, D]``.  When ``H_kv == 1``
    the chain is equivalent to a single ``Expand`` because the head dim can be
    broadcast directly.
    """

    def match(self, node: gs.Node) -> bool:
        if node.op != "Unsqueeze" or not node.inputs or not node.outputs:
            return False
        unsqueeze_out = node.outputs[0]
        if len(unsqueeze_out.outputs) != 1:
            return False
        expand_node: gs.Node = unsqueeze_out.outputs[0]
        if expand_node.op != "Expand" or not expand_node.outputs:
            return False
        expand_out = expand_node.outputs[0]
        if len(expand_out.outputs) != 1:
            return False
        reshape_node: gs.Node = expand_out.outputs[0]
        if reshape_node.op != "Reshape" or not reshape_node.outputs:
            return False

        inp_shape = getattr(node.inputs[0], "shape", None)
        final_shape = getattr(reshape_node.outputs[0], "shape", None)
        if inp_shape is None or final_shape is None:
            return False
        if not all(isinstance(d, (int, np.integer)) for d in inp_shape):
            return False
        if not all(isinstance(d, (int, np.integer)) for d in final_shape):
            return False

        inp_shape = [int(d) for d in inp_shape]
        final_shape = [int(d) for d in final_shape]

        if len(inp_shape) != len(final_shape):
            return False

        axes = None
        if len(node.inputs) > 1 and isinstance(node.inputs[1], gs.Constant):
            axes = node.inputs[1].values.flatten().tolist()
        elif "axes" in node.attrs:
            axes = list(node.attrs["axes"])
        if axes is None or len(axes) != 1:
            return False
        axis = int(axes[0])
        ndim_after = len(inp_shape) + 1
        if axis < 0:
            axis = ndim_after + axis

        # Collapsible when the dim adjacent to the insertion point is 1,
        # meaning a direct Expand on the input can replace the full chain.
        return 0 < axis <= len(inp_shape) and inp_shape[axis - 1] == 1

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Unsqueeze")
        expand_node: gs.Node = node.outputs[0].outputs[0]
        reshape_node: gs.Node = expand_node.outputs[0].outputs[0]

        inp = node.inputs[0]
        final_out = reshape_node.outputs[0]
        final_shape = [int(d) for d in final_out.shape]
        consumers: list[gs.Node] = list(final_out.outputs)

        expand_shape_const = gs.Constant(
            name=node.name + "_gqa_expand_shape",
            values=np.array(final_shape, dtype=np.int64)
        )
        new_expand_out: gs.Variable = self.graph.layer(
            name=node.name + "_gqa_expand",
            op="Expand",
            inputs=[inp, expand_shape_const],
            outputs=[gs.Variable(
                name=final_out.name + "_expanded",
                dtype=final_out.dtype,
                shape=final_shape
            )]
        )[0]
        rewire_consumers(consumers, final_out, new_expand_out)
        for i, graph_out in enumerate(self.graph.outputs):
            if graph_out is final_out:
                self.graph.outputs[i] = new_expand_out

        node.inputs.clear()
        node.outputs.clear()
        expand_node.inputs.clear()
        expand_node.outputs.clear()
        reshape_node.inputs.clear()
        reshape_node.outputs.clear()
        self._logger.debug(
            "Collapsed GQA broadcast at '%s' into single Expand -> %s",
            node.name, final_shape
        )

def _producer(tensor: gs.Tensor, op: str) -> gs.Node | None:
    node = tensor.inputs[0] if tensor.inputs else None
    return node if node is not None and node.op == op else None


def _scale_of(mul: gs.Node | None) -> tuple[gs.Tensor, float] | None:
    """Return ``(data, scale)`` if ``mul`` multiplies by a scalar constant."""
    if mul is None:
        return None
    data, const = mul.inputs
    values = None
    if isinstance(const, gs.Constant):
        values = const.values
    elif const.inputs and const.inputs[0].op == "Constant":
        # Newer exports (e.g. Qwen3) emit the scale as a Constant node.
        values = const.inputs[0].attrs["value"].values
    if values is None or values.size != 1:
        return None
    return data, float(values.ravel()[0])

@dataclass
class GroupQueryHeads(OnnxGraphEdit):
    """
    Attend against the un-expanded KV caches instead of ``repeat_kv`` copies.

    Exported GQA decode attention expands each ``[1, kv, S, D]`` cache to
    ``[1, heads, S, D]`` (Unsqueeze -> Expand -> Reshape) and applies half of
    the softmax scale to the expanded K. This rewrites the layer to::

        Qg = Reshape(Q * (q_scale * k_scale), [1, kv, heads / kv, D])
        O  = Softmax(Qg @ Transpose(K) + mask) @ V      # [1, kv, heads/kv, D]
        O  = Reshape(O, [1, heads, 1, D])

    Query head ``h`` maps to KV group ``h // (heads / kv)``, matching HF's
    ``repeat_kv``. This removes the per-step copy and scale of the full cache.
    ``chunk_len=None`` keeps the new-token axis symbolic; fixed chunks retain
    the same grouped head order.

    Args:
        num_heads (int): Number of query heads
        num_kv_heads (int): Number of key/value heads
        head_dim (int): Head dimension
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    chunk_len: int | None = 1

    @staticmethod
    def _unrepeated(tensor: gs.Tensor, *ops: str) -> gs.Tensor | None:
        """Follow the producer chain ``ops`` back from ``tensor``; return the chain input."""
        for op in ops:
            node = _producer(tensor, op)
            if node is None:
                return None
            tensor = node.inputs[0]
        return tensor

    def _pattern(self, scores: gs.Node):
        q = _scale_of(_producer(scores.inputs[0], "Mul"))
        k = _scale_of(_producer(scores.inputs[1], "Mul"))
        if q is None or k is None:
            return None
        k_cache = self._unrepeated(k[0], "Transpose", "Reshape", "Expand", "Unsqueeze")
        mask_add = next((user for user in scores.outputs[0].outputs if user.op == "Add"), None)
        softmax = mask_add.outputs[0].outputs[0] if mask_add and mask_add.outputs[0].outputs else None
        context = softmax.outputs[0].outputs[0] if softmax and softmax.op == "Softmax" else None
        if k_cache is None or context is None or context.op != "MatMul":
            return None
        v_cache = self._unrepeated(context.inputs[1], "Reshape", "Expand", "Unsqueeze")
        if v_cache is None:
            return None
        return q, k[1], k_cache, v_cache, mask_add, softmax, context

    def match(self, node: gs.Node) -> bool:
        return node.op == "MatMul" and self._pattern(node) is not None

    def transform(self, node: gs.Node):
        self._check_node_op(node, "MatMul")
        (q, q_scale), k_scale, k_cache, v_cache, mask_add, softmax, context = self._pattern(node)
        base = node.name.removesuffix("MatMul")
        heads, kv_heads, head_dim = self.num_heads, self.num_kv_heads, self.head_dim
        group = heads // kv_heads
        tokens = None if self.chunk_len is None else group * self.chunk_len
        dtype = q.dtype or np.float32

        q_grouped = self.graph.layer(
            name=base + "GQA/QReshape",
            op="Reshape",
            inputs=[
                self.graph.layer(
                    name=base + "GQA/QScale",
                    op="Mul",
                    inputs=[q, np.array(q_scale * k_scale, dtype=np.float32)],
                    outputs=[gs.Variable(base + "GQA/q_scaled", dtype=dtype, shape=[1, heads, self.chunk_len, head_dim])],
                )[0],
                np.array([1, kv_heads, -1, head_dim], dtype=np.int64),
            ],
            outputs=[gs.Variable(base + "GQA/q", dtype=dtype, shape=[1, kv_heads, tokens, head_dim])],
        )[0]
        k_transposed = self.graph.layer(
            name=base + "GQA/KTranspose",
            op="Transpose",
            attrs={"perm": [0, 1, 3, 2]},
            inputs=[k_cache],
            outputs=[gs.Variable(base + "GQA/k_t", dtype=dtype)],
        )[0]

        # Scores [1, kv, group, S]; the [1, 1, 1, S] mask Add still broadcasts.
        node.inputs = [q_grouped, k_transposed]
        if self.chunk_len != 1:
            length = k_cache.shape[-2]
            scores = node.outputs[0]
            rows = self.graph.layer(name=base + "GQA/ScoreRows", op="Reshape",
                inputs=[scores, np.array([1, kv_heads, group, -1, length], dtype=np.int64)],
                outputs=[gs.Variable(base + "GQA/score_rows", dtype=dtype)])[0]
            mask_add.inputs[0] = rows
            probs = softmax.outputs[0]
            flattened = self.graph.layer(name=base + "GQA/ProbabilityRows", op="Reshape",
                inputs=[probs, np.array([1, kv_heads, -1, length], dtype=np.int64)],
                outputs=[gs.Variable(base + "GQA/probability_rows", dtype=dtype)])[0]
            context.inputs[0] = flattened
        for tensor in (node.outputs[0], mask_add.outputs[0], softmax.outputs[0]):
            tensor.shape = None

        # Context [1, kv, group, D] -> [1, heads, 1, D] for the unchanged head merge.
        context_out = context.outputs[0]
        grouped_out = gs.Variable(base + "GQA/context", dtype=dtype, shape=[1, kv_heads, tokens, head_dim])
        context.inputs = [context.inputs[0], v_cache]
        context.outputs = [grouped_out]
        self.graph.layer(
            name=base + "GQA/ContextReshape",
            op="Reshape",
            inputs=[grouped_out, np.array([1, heads, -1, head_dim], dtype=np.int64)],
            outputs=[context_out],
        )

        self._logger.debug(
            "Grouped %d query heads over %d KV heads at '%s'", heads, kv_heads, node.name
        )

@dataclass
class ReadOnlyKVCache(OnnxGraphEdit):
    """
    Read the combined KV caches without writing them, and output only the new rows.

    After ``ReplaceDynamicKVCache`` and ``combine_kv_io_tensors`` every step reads
    each ``[1, 2 * kv, L, D]`` cache, blends the ``T`` new rows into it with a
    full-size Where, transposes all of K for the scores and returns the whole cache.
    This rewrites each attention layer so that it only reads the cache::

        Qg      = Reshape(Q * k_scale, [1, kv, g * T, D])           # g = heads / kv
        s_past  = (K_past @ Qg^T)^T + past_mask                     # [1, kv, g * T, L]
        s_new   = Qg @ k_new^T + causal_mask                        # [1, kv, g * T, T]
        p       = Softmax(Concat(s_past, s_new))
        O       = p[..., :L] @ V_past + p[..., L:] @ v_new          # -> [1, heads, T, D]
        present = Concat(k_new, v_new, axis=1)                     # [1, 2 * kv, T, D]

    The softmax covers the same keys as before, so the output is unchanged. The
    past mask keeps cache rows before the chunk start, the causal mask the new rows
    up to each query's own. Symbolic exports use head-major ``[1, 2 * kv, L, D]``
    caches, so each head is a contiguous matrix. The runtime writes the new
    rows of each head at the chunk start position. Fixed-size exports retain
    their time-major cache and transpose the present rows to match.

    Matches a Softmax between a scores MatMul ``Q @ [Mul(k_scale)] Transpose(K)``
    (with any mask Add and a 5-D row Reshape in between) and a context MatMul
    ``p @ V``, where K and V are the ``ReplaceDynamicKVCache`` blends of a combined
    cache input. The query may be grouped by KV head (``[1, kv, g * T, D]``) or one
    row per head over a single KV head (``[1, heads, T, D]``).

    Args:
        num_heads (int): Number of query heads
        num_kv_heads (int): Number of key/value heads
        head_dim (int): Head dimension
        chunk_len (int | None): Number of new rows, or None for a symbolic sequence
        ring_buffer (bool): Store only W-1 past rows for selected sliding layers.
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    chunk_len: int | None = 1
    sliding_window: int | None = None
    sliding_layers: frozenset[int] = frozenset()
    ring_buffer: bool = False

    def __post_init__(self):
        if self.ring_buffer and self.sliding_window is not None and self.sliding_window < 2:
            raise ValueError("ring buffers require sliding_window >= 2")
        if self.chunk_len is not None and self.sliding_window is not None and self.sliding_layers and not 1 <= self.chunk_len < self.sliding_window:
            raise ValueError("chunk_len must be positive and less than sliding_window")
        return super().__post_init__()


    @staticmethod
    def _cache_blend(tensor: gs.Tensor, chunk_len: int | None):
        """Return ``(update_mask, new_rows, past_slice)`` of a KV cache blend."""
        blend = _producer(tensor, "Where")
        if blend is None:
            return None
        mask, placed, past = blend.inputs
        if chunk_len != 1:
            # Rows placed by a one-hot MatMul (ReplaceDynamicKVCache).
            place = _producer(placed, "MatMul")
            if place is None:
                return None
            placed = place.inputs[1]
        past_slice = _producer(past, "Slice")
        if past_slice is None or not isinstance(past_slice.inputs[1], gs.Constant):
            return None
        return mask, placed, past_slice

    def _pattern(self, softmax: gs.Node):
        tensor = softmax.inputs[0]
        while (node := tensor.inputs[0] if tensor.inputs else None) is not None and node.op in ("Add", "Reshape"):
            tensor = node.inputs[0]
        scores = _producer(tensor, "MatMul")
        probs = softmax.outputs[0]
        if scores is None or len(probs.outputs) != 1:
            return None
        context = probs.outputs[0]
        if context.op == "Reshape" and len(context.outputs[0].outputs) == 1:
            context = context.outputs[0].outputs[0]
        if context.op != "MatMul":
            return None

        q, k = scores.inputs
        k_scale = 1.0
        if (scaled := _scale_of(_producer(k, "Mul"))) is not None:
            k, k_scale = scaled
        transpose = _producer(k, "Transpose")
        if transpose is None or list(transpose.attrs.get("perm", [])) != [0, 1, 3, 2]:
            return None
        k_blend = self._cache_blend(transpose.inputs[0], self.chunk_len)
        v_blend = self._cache_blend(context.inputs[1], self.chunk_len)
        if k_blend is None or v_blend is None:
            return None
        cache = k_blend[2].inputs[0]
        if cache not in self.graph.inputs or v_blend[2].inputs[0] is not cache:
            return None
        present = next(
            (user.outputs[0] for user in transpose.inputs[0].outputs
             if user.op == "Concat" and user.outputs[0] in self.graph.outputs),
            None,
        )
        if present is None:
            return None
        return q, k_scale, k_blend, v_blend, cache, present, context

    def match(self, node: gs.Node) -> bool:
        return node.op == "Softmax" and self._pattern(node) is not None

    def _position(self, update_mask: gs.Tensor) -> gs.Tensor:
        """Chunk start position compared against the cache rows in the update mask."""
        node = update_mask.inputs[0]
        if node.op == "And":
            node = node.inputs[0].inputs[0]
        return node.inputs[1]

    def _row_offsets(self, new_rows, rows, name, dtype=np.int64):
        if self.chunk_len is not None:
            return gs.Constant(name, (np.arange(1 if self.chunk_len == 1 else rows) % self.chunk_len).astype(dtype).reshape(1, 1, -1, 1))
        _, offsets = _sequence_offsets(self.graph, new_rows, name)
        offsets = self.graph.layer(name=name + "_groups", op="Concat", attrs={"axis": 0},
            inputs=[offsets] * (self.num_heads // self.num_kv_heads),
            outputs=[gs.Variable(name + "_groups", dtype=np.int64)])[0]
        if np.dtype(dtype) != np.dtype(np.int64):
            offsets = self.graph.layer(name=name + "_cast", op="Cast", inputs=[offsets],
                attrs={"to": onnx.helper.np_dtype_to_tensor_dtype(np.dtype(dtype))},
                outputs=[gs.Variable(name + "_cast", dtype=dtype)])[0]
        return self.graph.layer(name=name + "_rows", op="Reshape",
            inputs=[offsets, np.array([1, 1, -1, 1], dtype=np.int64)],
            outputs=[gs.Variable(name + "_rows", dtype=dtype, shape=[1, 1, None, 1])])[0]

    def _symbolic_causal_mask(self, new_rows, keep, block, dtype):
        _, offsets = _sequence_offsets(self.graph, new_rows, "kv_new")
        query = self.graph.layer(name="kv_new_queries", op="Unsqueeze",
            inputs=[offsets, np.array([1], dtype=np.int64)],
            outputs=[gs.Variable("kv_new_queries", dtype=np.int64)])[0]
        causal = self.graph.layer(name="kv_new_causal", op="LessOrEqual", inputs=[offsets, query],
            outputs=[gs.Variable("kv_new_causal", dtype=np.bool_)])[0]
        mask = self.graph.layer(name="kv_new_causal_mask", op="Where", inputs=[causal, keep, block],
            outputs=[gs.Variable("kv_new_causal_mask", dtype=dtype)])[0]
        mask = self.graph.layer(name="kv_new_group_mask", op="Concat", attrs={"axis": 0},
            inputs=[mask] * (self.num_heads // self.num_kv_heads),
            outputs=[gs.Variable("kv_new_group_mask", dtype=dtype)])[0]
        return self.graph.layer(name="kv_new_mask", op="Unsqueeze",
            inputs=[mask, np.array([0, 1], dtype=np.int64)],
            outputs=[gs.Variable("kv_new_mask", dtype=dtype, shape=[1, 1, None, None])])[0]

    def _symbolic_window_mask(self, new_rows, rows, new_mask, block, dtype):
        _, columns = _sequence_offsets(self.graph, new_rows, "kv_new_window")
        query = self._row_offsets(new_rows, rows, "kv_new_window_query")
        lower = self.graph.layer(name="kv_new_window_lower", op="Sub",
            inputs=[query, np.array(self.sliding_window, dtype=np.int64)],
            outputs=[gs.Variable("kv_new_window_lower", dtype=np.int64)])[0]
        recent = self.graph.layer(name="kv_new_window_recent", op="Greater", inputs=[columns, lower],
            outputs=[gs.Variable("kv_new_window_recent", dtype=np.bool_)])[0]
        return self.graph.layer(name="kv_new_mask_sliding", op="Where", inputs=[recent, new_mask, block],
            outputs=[gs.Variable("kv_new_mask_sliding", dtype=dtype)])[0]

    def _masks(self, position: gs.Tensor, max_len: int, rows: int, dtype, sliding: bool = False, new_rows: gs.Tensor | None = None) -> tuple[gs.Tensor, gs.Tensor | None]:
        """Past-row mask ``[1, 1, 1, L]`` and causal new-row mask ``[1, 1, rows, T]``, shared by all layers."""
        tensors = self.graph.tensors()
        keep = tensors.get("attn_mask_keep") or gs.Constant("attn_mask_keep", np.asarray(0.0, dtype=np.float32))
        block = tensors.get("attn_mask_block") or gs.Constant("attn_mask_block", np.asarray(-1e9, dtype=np.float32))
        if (past_mask := tensors.get("kv_past_mask")) is None:
            time_axis = gs.Constant(
                "kv_time_axis",
                np.arange(max_len, dtype=np.dtype(position.dtype or np.int64)).reshape(1, 1, 1, max_len),
            )
            before = self.graph.layer(
                name="kv_past_rows", op="Less", inputs=[time_axis, position],
                outputs=[gs.Variable("kv_past_rows_bool", dtype=onnx.TensorProto.BOOL, shape=[1, 1, 1, max_len])],
            )[0]
            past_mask = self.graph.layer(
                name="kv_past_mask", op="Where", inputs=[before, keep, block],
                outputs=[gs.Variable("kv_past_mask", dtype=dtype, shape=[1, 1, 1, max_len])],
            )[0]
        new_mask = None
        if self.chunk_len is None:
            new_mask = tensors.get("kv_new_mask")
            if new_mask is None:
                new_mask = self._symbolic_causal_mask(new_rows, keep, block, dtype)
        elif self.chunk_len > 1 and (new_mask := tensors.get("kv_new_mask")) is None:
            # Query row r is chunk row r % T; it sees new rows up to its own. A float
            # constant, as torq-compile 2.3.0 miscompiles a Where over a constant boolean tensor.
            t = self.chunk_len
            causal = np.arange(t)[None, :] <= (np.arange(rows) % t)[:, None]
            new_mask = gs.Constant(
                "kv_new_mask",
                np.where(causal, keep.values, block.values).astype(np.float32).reshape(1, 1, rows, t),
                export_dtype=getattr(block, "export_dtype", None),
            )
        if sliding:
            sliding_mask = tensors.get("kv_past_mask_sliding")
            if sliding_mask is None:
                shape = [1, 1, rows if self.chunk_len != 1 else 1, max_len]
                offsets = self._row_offsets(new_rows, rows, "kv_window_offsets")
                lower_shape = [1, 1, shape[2], 1]
                if self.chunk_len == 1:
                    # Keep scalar arithmetic at the position's rank: compiler
                    # 2.3.0 cannot lower a rank-changing scalar Add.
                    offsets = gs.Constant("kv_window_scalar_offset", offsets.values.reshape(position.shape))
                    lower_shape = position.shape
                lower = self.graph.layer(
                    name="kv_window_lower", op="Add",
                    inputs=[position, offsets],
                    outputs=[gs.Variable("kv_window_lower", dtype=position.dtype, shape=lower_shape)],
                )[0]
                lower = self.graph.layer(name="kv_window_start", op="Sub",
                    inputs=[lower, np.array(self.sliding_window, dtype=np.int64)],
                    outputs=[gs.Variable("kv_window_start", dtype=position.dtype, shape=lower_shape)])[0]
                recent = self.graph.layer(
                    name="kv_window_recent", op="Greater", inputs=[self.graph.tensors()["kv_time_axis"], lower],
                    outputs=[gs.Variable("kv_window_recent", dtype=np.bool_, shape=shape)],
                )[0]
                sliding_mask = self.graph.layer(
                    name="kv_past_mask_sliding", op="Where", inputs=[recent, past_mask, block],
                    outputs=[gs.Variable("kv_past_mask_sliding", dtype=dtype, shape=shape)],
                )[0]
            past_mask = sliding_mask
            if self.chunk_len is None:
                window_mask = tensors.get("kv_new_mask_sliding")
                if window_mask is None:
                    window_mask = self._symbolic_window_mask(new_rows, rows, new_mask, block, dtype)
                new_mask = window_mask
        return past_mask, new_mask

    def _ring_mask(self, position, rows, dtype, new_rows=None):
        """Mask physical slots using the absolute positions they held before this step."""
        tensors = self.graph.tensors()
        if (mask := tensors.get("kv_ring_mask")) is not None:
            return mask
        length = self.sliding_window - 1
        # The accelerator compiler cannot lower this arithmetic in int64.
        position = self.graph.layer(name="kv_ring_position", op="Cast", inputs=[position],
            attrs={"to": onnx.TensorProto.INT32},
            outputs=[gs.Variable("kv_ring_position", dtype=np.int32, shape=position.shape)])[0]
        itype = np.dtype(position.dtype or np.int64)
        shape = [1, 1, rows if self.chunk_len != 1 else 1, length]

        def op(name, kind, inputs, out_shape):
            return self.graph.layer(name=name, op=kind, inputs=inputs,
                outputs=[gs.Variable(name, dtype=np.bool_ if kind in ("Less", "Greater", "GreaterOrEqual") else position.dtype, shape=out_shape)])[0]

        period = gs.Constant("kv_ring_period", np.full(position.shape, length, dtype=itype))
        turn = op("kv_ring_turn", "Div", [position, period], position.shape)
        cycle = op("kv_ring_cycle", "Mul", [turn, period], position.shape)
        start = op("kv_ring_start", "Sub", [position, cycle], position.shape)
        slots = gs.Constant("kv_ring_slots", np.arange(length, dtype=itype).reshape(1, 1, 1, length))
        current = op("kv_ring_current", "Add", [cycle, slots], [1, 1, 1, length])
        previous = op("kv_ring_previous", "Sub", [current, period], [1, 1, 1, length])
        before = op("kv_ring_before", "Less", [slots, start], [1, 1, 1, length])
        offsets = self._row_offsets(new_rows, rows, "kv_ring_offsets", itype)
        if self.chunk_len == 1:
            offsets = gs.Constant("kv_ring_scalar_offset", offsets.values.reshape(position.shape))
        lower_shape = [1, 1, shape[2], 1] if self.chunk_len != 1 else position.shape
        query = op("kv_ring_query", "Add", [position, offsets], lower_shape)
        lower = op("kv_ring_lower", "Sub", [query, np.array(self.sliding_window, dtype=itype)], lower_shape)
        keep, block = tensors["attn_mask_keep"], tensors["attn_mask_block"]

        def mask(name, condition, yes, no, out_shape):
            return self.graph.layer(name=name, op="Where", inputs=[condition, yes, no],
                outputs=[gs.Variable(name, dtype=dtype, shape=out_shape)])[0]

        masks = []
        for label, absolute in (("current", current), ("previous", previous)):
            valid = op(f"kv_ring_{label}_valid", "GreaterOrEqual", [absolute, gs.Constant(f"kv_ring_{label}_zero", np.asarray(0, dtype=itype))], [1, 1, 1, length])
            recent = op(f"kv_ring_{label}_recent", "Greater", [absolute, lower], shape)
            warmup = mask(f"kv_ring_{label}_warmup", valid, keep, block, [1, 1, 1, length])
            masks.append(mask(f"kv_ring_{label}_mask", recent, warmup, block, shape))
        return mask("kv_ring_mask", before, masks[0], masks[1], shape)

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Softmax")
        q, k_scale, k_blend, v_blend, cache, present, context = self._pattern(node)
        sliding = _is_sliding_layer(cache, self.sliding_window, self.sliding_layers)
        base = node.name.rsplit("/", 1)[0] + "/ReadOnlyKV/"
        heads, kv, d, t = self.num_heads, self.num_kv_heads, self.head_dim, self.chunk_len
        rows = None if t is None else heads // kv * t
        linear_length = cache.shape[2]
        max_len = self.sliding_window - 1 if sliding and self.ring_buffer else cache.shape[2]
        score_length = None if t is None else max_len + t
        dtype = q.dtype or np.float32
        k_new, v_new = k_blend[1], v_blend[1]
        k_offset = int(k_blend[2].inputs[1].values.ravel()[0])
        v_offset = int(v_blend[2].inputs[1].values.ravel()[0])

        def var(name, shape):
            return gs.Variable(base + name, dtype=dtype, shape=shape)

        def reshape_shape(shape):
            return np.array([dim if dim is not None else -1 for dim in shape], dtype=np.int64)

        def layer(op, name, inputs, shape, **attrs):
            return self.graph.layer(name=base + name, op=op, inputs=inputs, outputs=[var(name, shape)], attrs=attrs)[0]

        def head(tensor, axis, index, shape, name):
            """Index ``index`` of ``axis``, reshaped to ``shape``."""
            sliced = layer("Slice", name + "_slice", [
                tensor, np.array([index], dtype=np.int64), np.array([index + 1], dtype=np.int64),
                np.array([axis], dtype=np.int64),
            ], None)
            return layer("Reshape", name, [sliced, reshape_shape(shape)], shape)

        cache.shape = [1, 2 * kv, max_len, d] if t is None else [1, max_len, 2 * kv, d]
        head_axis = 1 if t is None else 2
        k_heads = [head(cache, head_axis, k_offset + i, [1, max_len, d], f"k{i}") for i in range(kv)]
        v_heads = [head(cache, head_axis, v_offset + i, [1, max_len, d], f"v{i}") for i in range(kv)]
        position = self._position(k_blend[0])
        ring = sliding and self.ring_buffer
        # The linear masks share the global length; rings have a separate slot axis.
        past_mask, new_mask = self._masks(position, linear_length, rows, dtype, sliding, k_new)
        if ring:
            past_mask = self._ring_mask(position, rows, dtype, k_new)

        if k_scale != 1.0:
            q = layer("Mul", "q_scaled", [q, np.array(k_scale, dtype=np.float32)], None)
        qg = layer("Reshape", "q", [q, reshape_shape([1, kv, rows, d])], [1, kv, rows, d])
        if rows is not None and rows > d:
            # Prefill: transposing each [L, D] K slice is cheaper than the [L, rows] scores.
            past_scores = [
                layer("MatMul", f"scores{i}", [
                    head(qg, 1, i, [1, rows, d], f"q{i}"),
                    layer("Transpose", f"k_t{i}", [k_heads[i]], [1, d, max_len], perm=[0, 2, 1]),
                ], [1, rows, max_len])
                for i in range(kv)
            ]
            past_scores = layer("Concat", "scores_heads", past_scores, [kv, rows, max_len], axis=0)
            past_scores = layer("Reshape", "past_scores", [past_scores, reshape_shape([1, kv, rows, max_len])], [1, kv, rows, max_len])
        else:
            q_t = layer("Transpose", "q_t", [qg], [1, kv, d, rows], perm=[0, 1, 3, 2])
            past_scores = [
                layer("MatMul", f"scores_t{i}", [k_heads[i], head(q_t, 1, i, [1, d, rows], f"q_t{i}")], [1, max_len, rows])
                for i in range(kv)
            ]
            past_scores = layer("Concat", "scores_t_heads", past_scores, [kv, max_len, rows], axis=0)
            past_scores = layer("Reshape", "scores_t", [past_scores, reshape_shape([1, kv, max_len, rows])], [1, kv, max_len, rows])
            past_scores = layer("Transpose", "past_scores", [past_scores], [1, kv, rows, max_len], perm=[0, 1, 3, 2])
        past_scores = layer("Add", "past_scores_masked", [past_scores, past_mask], [1, kv, rows, max_len])
        k_new_t = layer("Transpose", "k_new_t", [k_new], [1, kv, d, t], perm=[0, 1, 3, 2])
        new_scores = layer("MatMul", "new_scores", [qg, k_new_t], [1, kv, rows, t])
        if new_mask is not None:
            new_scores = layer("Add", "new_scores_masked", [new_scores, new_mask], [1, kv, rows, t])
        scores = layer("Concat", "scores", [past_scores, new_scores], [1, kv, rows, score_length], axis=-1)
        probs = layer("Softmax", "probs", [scores], [1, kv, rows, score_length], axis=-1)
        if t is None:
            past_probs = layer("Slice", "past_probs", [probs, np.array([0], dtype=np.int64),
                np.array([max_len], dtype=np.int64), np.array([-1], dtype=np.int64)], [1, kv, rows, max_len])
            new_probs = layer("Slice", "new_probs", [probs, np.array([max_len], dtype=np.int64),
                np.array([np.iinfo(np.int64).max], dtype=np.int64), np.array([-1], dtype=np.int64)], [1, kv, rows, t])
        else:
            past_probs, new_probs = self.graph.layer(
                name=base + "probs_split", op="Split", attrs={"axis": -1},
                inputs=[probs, np.array([max_len, t], dtype=np.int64)],
                outputs=[var("past_probs", [1, kv, rows, max_len]), var("new_probs", [1, kv, rows, t])],
            )
        past_context = [
            layer("MatMul", f"context{i}", [head(past_probs, 1, i, [1, rows, max_len], f"probs{i}"), v_heads[i]], [1, rows, d])
            for i in range(kv)
        ]
        past_context = layer("Concat", "context_heads", past_context, [kv, rows, d], axis=0)
        past_context = layer("Reshape", "past_context", [past_context, reshape_shape([1, kv, rows, d])], [1, kv, rows, d])
        new_context = layer("MatMul", "new_context", [new_probs, v_new], [1, kv, rows, d])
        context_sum = layer("Add", "context_sum", [past_context, new_context], [1, kv, rows, d])
        attended = layer("Reshape", "context", [context_sum, reshape_shape([1, heads, t, d])], [1, heads, t, d])
        context_out = context.outputs[0]
        rewire_consumers(list(context_out.outputs), context_out, attended)
        if any(out is context_out for out in self.graph.outputs):
            attended.name, context_out.name = context_out.name, context_out.name + "_blended"
            self.graph.outputs = [attended if out is context_out else out for out in self.graph.outputs]

        # Output only the new rows, in the cache's layout.
        new_rows = layer("Concat", "new_kv", [k_new, v_new], [1, 2 * kv, "sequence_length" if t is None else t, d], axis=1)
        rows_out = new_rows if t is None else layer("Transpose", "present", [new_rows], [1, t, 2 * kv, d], perm=[0, 2, 1, 3])
        rows_out.name, rows_out.dtype = present.name, present.dtype or dtype
        present.name += "_blended"
        self.graph.outputs = [rows_out if out is present else out for out in self.graph.outputs]
        node.inputs.clear()
        node.outputs.clear()

        self._logger.debug("Made the KV cache '%s' read-only at '%s'", cache.name, node.name)


@dataclass
class PrecomputeRotaryTables(OnnxGraphEdit):
    """
    Replace rotary ``Sin``/``Cos`` of integer positions with exact table lookups.

    Exports compute rotary angles as ``float(position) * inv_freq``. In bf16 the
    position and the angle keep 8 mantissa bits, so positions above 256 lose their
    phase. For each ``Sin``/``Cos`` whose angle is linear in one integer tensor, the
    edit splits each position ``p < max_positions`` into ``p = B * h + l`` and
    selects cos/sin of both partial angles from fp64 tables with one-hot MatMuls,
    which are exact in any dtype (Torq has no NPU lowering for a data-dependent
    Gather). The angle-addition identities combine the parts. The tables and one-hot
    vectors have about ``sqrt(max_positions)`` rows, and equal angles share them.
    Weight quantizers must skip the MatMuls whose names contain ``TABLE_NAME``.
    Capacities up to ``EXACT_BF16_POSITIONS`` keep their graphs: bf16 holds those
    positions exactly.

    Args:
        max_positions (int): Number of supported positions
    """

    TABLE_NAME = "/rotary_table"
    EXACT_BF16_POSITIONS = 256

    max_positions: int

    def __post_init__(self):
        super().__post_init__()
        self._base = math.isqrt(self.max_positions - 1) + 1
        self._onehots: dict[str, tuple[gs.Variable, gs.Variable]] = {}
        self._parts: dict[tuple[str, bytes, bytes], dict[str, gs.Variable]] = {}

    def match(self, node: gs.Node) -> bool:
        return self.max_positions > self.EXACT_BF16_POSITIONS and node.op in ("Sin", "Cos")

    @staticmethod
    def _np_dtype(tensor: gs.Variable) -> np.dtype | None:
        if isinstance(tensor.dtype, int):
            return onnx.helper.tensor_dtype_to_np_dtype(tensor.dtype)
        return None if tensor.dtype is None else np.dtype(tensor.dtype)

    @classmethod
    def _position_subgraph(cls, node: gs.Node) -> tuple[gs.Variable, list[gs.Node]] | None:
        nodes: dict[int, gs.Node] = {}
        leaves: dict[str, gs.Variable] = {}
        stack = [node]
        while stack:
            current = stack.pop()
            if id(current) in nodes:
                continue
            nodes[id(current)] = current
            for tensor in current.inputs:
                if isinstance(tensor, gs.Constant) or not tensor.name:
                    continue
                if (dtype := cls._np_dtype(tensor)) is not None and np.issubdtype(dtype, np.integer):
                    leaves[tensor.name] = tensor
                elif not tensor.inputs:
                    return None
                else:
                    stack.append(tensor.inputs[0])
        positions = next(iter(leaves.values())) if len(leaves) == 1 else None
        if positions is None or positions.shape is None or sum(not isinstance(d, int) for d in positions.shape) > 1:
            return None
        return positions, list(nodes.values())

    def _angles(self, positions: gs.Variable, nodes: list[gs.Node], angle: gs.Variable) -> tuple[np.ndarray, tuple[int, ...]] | None:
        model = gs.export_onnx(gs.Graph(nodes=nodes, inputs=[positions], outputs=[angle], opset=self.graph.opset))
        session = make_cpu_session(model.SerializeToString())
        shape = list(positions.shape)
        dynamic = next((i for i, d in enumerate(shape) if not isinstance(d, int)), None)
        if dynamic is None:
            count = int(np.prod(shape))
            run = lambda ids: session.run(None, {positions.name: ids.astype(self._np_dtype(positions)).reshape(shape)})[0]
            out_shape = run(np.arange(count)).shape
        else:
            fixed = math.prod(d for d in shape if isinstance(d, int))
            if fixed != 1:
                return None
            def run(ids):
                concrete = [len(ids) if i == dynamic else d for i, d in enumerate(shape)]
                return session.run(None, {positions.name: ids.astype(self._np_dtype(positions)).reshape(concrete)})[0]
            two, three = run(np.arange(2)).shape, run(np.arange(3)).shape
            changing = [i for i, (a, b) in enumerate(zip(two, three)) if a != b]
            if len(changing) != 1:
                return None
            out_shape = tuple(-1 if i in changing else d for i, d in enumerate(two))
            count = self.max_positions
        rows = [run(np.arange(start, start + count)).reshape(count, -1) for start in range(0, self.max_positions, count)]
        # Row i must depend only on flattened position i.
        if not np.array_equal(run(np.arange(count)[::-1]).reshape(count, -1), rows[0][::-1]):
            return None
        return np.concatenate(rows)[:self.max_positions], out_shape

    def _onehot(self, name: str, digits: gs.Variable, size: int, dtype: np.dtype) -> gs.Variable:
        mask = self.graph.layer(
            name=name + "/Equal", op="Equal", inputs=[digits, np.arange(size, dtype=digits.dtype)],
            outputs=[gs.Variable(name + "/mask", dtype=np.bool_, shape=[digits.shape[0], size])],
        )[0]
        return self.graph.layer(
            name=name + "/Cast", op="Cast", attrs={"to": onnx.helper.np_dtype_to_tensor_dtype(dtype)},
            inputs=[mask], outputs=[gs.Variable(name, dtype=dtype, shape=[digits.shape[0], size])],
        )[0]

    def _digit_onehots(self, positions: gs.Variable, count: int, dtype: np.dtype) -> tuple[gs.Variable, gs.Variable]:
        if positions.name not in self._onehots:
            base, int_dtype = f"{positions.name}/rotary_onehot", self._np_dtype(positions)
            radix = np.array([self._base], dtype=int_dtype)
            layer = lambda op, suffix, inputs: self.graph.layer(
                name=base + suffix, op=op, inputs=inputs,
                outputs=[gs.Variable(base + suffix + "_out", dtype=int_dtype, shape=[count, 1])],
            )[0]
            flat = layer("Reshape", "/positions", [positions, np.array([-1 if count is None else count, 1], dtype=np.int64)])
            high = layer("Div", "/high", [flat, radix])
            low = layer("Sub", "/low", [flat, layer("Mul", "/high_scaled", [high, radix])])
            rows = -(-self.max_positions // self._base)
            self._onehots[positions.name] = (
                self._onehot(base + "/high_onehot", high, rows, dtype),
                self._onehot(base + "/low_onehot", low, self._base, dtype),
            )
        return self._onehots[positions.name]

    def _angle_parts(self, positions: gs.Variable, count: int, offset: np.ndarray, step: np.ndarray, dtype: np.dtype) -> dict[str, gs.Variable]:
        key = (positions.name, offset.tobytes(), step.tobytes())
        if key not in self._parts:
            high, low = self._digit_onehots(positions, count, dtype)
            rows = np.arange(high.shape[1])[:, None] * self._base
            angles = {"high": offset + rows * step, "low": np.arange(self._base)[:, None] * step}
            parts = {}
            for part, onehot in (("high", high), ("low", low)):
                for fn in ("cos", "sin"):
                    name = f"{positions.name}{self.TABLE_NAME}_{len(self._parts)}/{fn}_{part}"
                    table = getattr(np, fn)(angles[part]).astype(dtype)
                    parts[f"{fn}_{part}"] = self.graph.layer(
                        name=name, op="MatMul", inputs=[onehot, gs.Constant(name, table)],
                        outputs=[gs.Variable(name + "_selected", dtype=dtype, shape=[count, table.shape[1]])],
                    )[0]
            self._parts[key] = parts
        return self._parts[key]

    def transform(self, node: gs.Node):
        angle = node.inputs[0]
        found = self._position_subgraph(angle.inputs[0]) if angle.inputs else None
        if found is None:
            self._logger.debug("'%s' does not depend on positions only, skipping", node.name)
            return
        positions, nodes = found
        angle.dtype = angle.dtype or node.outputs[0].dtype
        if (found := self._angles(positions, nodes, angle)) is None:
            self._logger.warning("'%s' angle is not position-major in '%s', skipping", node.name, positions.name)
            return
        angles, shape = found
        count = int(np.prod(positions.shape)) if all(isinstance(d, int) for d in positions.shape) else None
        dtype = angles.dtype
        angles = angles.astype(np.float64)
        offset, step = angles[0], (angles[-1] - angles[0]) / (len(angles) - 1)
        if not np.allclose(angles, offset + np.arange(len(angles))[:, None] * step, rtol=1e-5, atol=1e-5):
            self._logger.warning("'%s' angle is not linear in '%s', skipping", node.name, positions.name)
            return

        p = self._angle_parts(positions, count, offset, step, dtype)
        # Unnamed nodes would give every replacement the same tensor names.
        name = node.name or node.outputs[0].name
        # cos(a + b) = cos a cos b - sin a sin b;  sin(a + b) = sin a cos b + cos a sin b
        if node.op == "Cos":
            pairs, combine = ((p["cos_high"], p["cos_low"]), (p["sin_high"], p["sin_low"])), "Sub"
        else:
            pairs, combine = ((p["sin_high"], p["cos_low"]), (p["cos_high"], p["sin_low"])), "Add"
        terms = [
            self.graph.layer(
                name=f"{name}/rotary_term{i}", op="Mul", inputs=list(pair),
                outputs=[gs.Variable(f"{name}/rotary_term{i}_out", dtype=dtype, shape=[count, angles.shape[1]])],
            )[0]
            for i, pair in enumerate(pairs)
        ]
        combined = self.graph.layer(
            name=f"{name}/rotary_{combine.lower()}", op=combine, inputs=terms,
            outputs=[gs.Variable(f"{name}/rotary_combined", dtype=dtype, shape=[count, angles.shape[1]])],
        )[0]
        out = node.outputs[0]
        replacement = self.graph.layer(
            name=name + "/rotary_reshape", op="Reshape", inputs=[combined, np.array(shape, dtype=np.int64)],
            outputs=[gs.Variable(out.name + "_table", dtype=dtype, shape=[None if d == -1 else d for d in shape])],
        )[0]
        rewire_consumers(out.outputs.copy(), out, replacement)
        if any(output is out for output in self.graph.outputs):
            original_name = out.name
            out.name += "_original"
            replacement.name = original_name
            self.graph.outputs = [replacement if output is out else output for output in self.graph.outputs]
        node.outputs.clear()
        self._logger.debug("Replaced '%s' with %d-position rotary tables", node.name, self.max_positions)


@dataclass
class ReplaceLegacyRotaryCache(OnnxGraphEdit):
    """
    Replace legacy per-layer ``rotary_emb`` cos/sin cache lookups with one-hot MatMuls.

    Exports from transformers <4.45 (e.g. Qwen2/Qwen2.5, Llama) keep a
    ``[max_position_embeddings, head_dim]`` cos/sin cache in every layer, slice it to
    ``Min(max_pos, past_len + seq_len)`` and gather rows by position. In the static
    graph positions are below ``max_len``, so the slice is the constant
    ``table[:max_len]``. Torq has no NPU lowering for a data-dependent Gather, so each
    row Gather becomes ``onehot(positions) @ table``, which is exact (one non-zero
    product). Identical tables are shared across layers, and each (table, positions)
    pair shares one MatMul. Weight quantizers must skip the MatMuls whose names
    contain ``TABLE_NAME``.

    Args:
        max_len (int): Number of supported positions
    """

    TABLE_NAME = "rotary_emb_cache_"

    max_len: int

    def __post_init__(self):
        super().__post_init__()
        self._tables: dict[bytes, gs.Constant] = {}
        self._onehots: dict[str, gs.Variable] = {}
        self._selected: dict[tuple[str, str], gs.Variable] = {}

    def match(self, node: gs.Node) -> bool:
        if node.op != "Slice" or "/rotary_emb/" not in node.name or len(node.inputs) < 2:
            return False
        table, starts = node.inputs[:2]
        return (
            isinstance(table, gs.Constant) and table.values.ndim == 2
            and isinstance(starts, gs.Constant) and not np.any(starts.values)
        )

    def _onehot(self, positions: gs.Variable, size: int, dtype: np.dtype) -> gs.Variable:
        if positions.name not in self._onehots:
            base = f"{positions.name}/rotary_cache_onehot"
            shape = None if positions.shape is None else [*positions.shape, size]
            unsqueezed = self.graph.layer(
                name=base + "/Unsqueeze", op="Unsqueeze", inputs=[positions, np.array([-1], dtype=np.int64)],
                outputs=[gs.Variable(base + "/positions", dtype=positions.dtype)],
            )[0]
            mask = self.graph.layer(
                name=base + "/Equal", op="Equal",
                inputs=[unsqueezed, gs.Constant(base + "/arange", np.arange(size, dtype=positions.dtype or np.int64))],
                outputs=[gs.Variable(base + "/mask", dtype=np.bool_, shape=shape)],
            )[0]
            self._onehots[positions.name] = self.graph.layer(
                name=base + "/Cast", op="Cast", attrs={"to": onnx.helper.np_dtype_to_tensor_dtype(dtype)},
                inputs=[mask], outputs=[gs.Variable(base, dtype=dtype, shape=shape)],
            )[0]
        return self._onehots[positions.name]

    def transform(self, node: gs.Node):
        self._check_node_op(node, "Slice")
        source = node.inputs[0]
        if source.values.shape[0] < self.max_len:
            raise ValueError(
                f"Rotary cache '{source.name}' has {source.values.shape[0]} positions, fewer than max_len={self.max_len}"
            )
        values = np.ascontiguousarray(source.values[:self.max_len])
        if (key := values.tobytes()) not in self._tables:
            self._tables[key] = gs.Constant(f"{self.TABLE_NAME}{len(self._tables)}", values)
        table = self._tables[key]

        out = node.outputs[0]
        for consumer in list(out.outputs):
            if consumer.op != "Gather" or consumer.inputs[0] is not out or consumer.attrs.get("axis", 0) != 0:
                self._logger.warning(
                    "Rotary cache '%s' feeds '%s' (%s), not a row Gather; its lookup keeps a data-dependent Gather",
                    node.name, consumer.name, consumer.op,
                )
                rewire_consumers([consumer], out, table)
                continue
            positions = consumer.inputs[1]
            if (pair := (table.name, positions.name)) not in self._selected:
                name = f"{table.name}/{positions.name}/OneHotMatMul"
                shape = None if positions.shape is None else [*positions.shape, values.shape[1]]
                self._selected[pair] = self.graph.layer(
                    name=name, op="MatMul", inputs=[self._onehot(positions, self.max_len, values.dtype), table],
                    outputs=[gs.Variable(name + "_out", dtype=values.dtype, shape=shape)],
                )[0]
            replace_node(consumer, [self._selected[pair]])
        node.outputs.clear()
        self._logger.debug("Replaced legacy rotary cache '%s' with %d-position one-hot lookups", node.name, self.max_len)


class CombineKVCacheMixin:
    """
    Mixin for combining separate key/value cache I/O tensors along the heads axis.

    Pairs key+value tensors per layer and merges them into single tensors
    with doubled head dimension: [..., H, L, D] -> [..., 2*H, L, D].

    Must be used with OnnxGraphEditor (defines self._graph, self._logger).
    """

    def combine_kv_io_tensors(
        self,
        kv_tensor_shape: list[int],
        *,
        input_prefix: str = "past_key_values",
        output_prefix: str = "present",
        kv_layer_re: str | re.Pattern = r"\.(\d+)\.(key|value)$",
        combined_name_fmt: str = "{prefix}.{layer}"
    ):
        if isinstance(kv_layer_re, str):
            kv_layer_re = re.compile(kv_layer_re)
        # concatenate along H axis: [..., H, L, D] <-> [..., 2*H, L, D]
        _H_DIM_AXIS = len(kv_tensor_shape) - 3

        def _get_kv_pairs(
            io_coll: list[gs.Variable], prefix: str
        ) -> list[tuple[int, gs.Variable, gs.Variable]]:
            io_dict: dict[int, dict[str, gs.Variable]] = defaultdict(dict)
            for io in io_coll:
                if not isinstance(io, gs.Variable):
                    raise TypeError(f"Expected gs.Variable, got {type(io)}")
                if list(io.shape) != kv_tensor_shape:
                    continue
                if not io.name.startswith(prefix):
                    continue
                m = kv_layer_re.search(io.name)
                if m is None:
                    continue
                layer, role = int(m.group(1)), m.group(2)
                if role in io_dict[layer]:
                    raise ValueError(
                        f"Duplicate {role} tensor for layer {layer}: "
                        f"'{io_dict[layer][role].name}' and '{io.name}'"
                    )
                io_dict[layer][role] = io
            kv_pairs: list[tuple[int, gs.Variable, gs.Variable]] = []
            for layer in sorted(io_dict):
                entry = io_dict[layer]
                if "key" not in entry or "value" not in entry:
                    raise ValueError(
                        f"Layer {layer} is missing "
                        f"{'key' if 'key' not in entry else 'value'} tensor"
                    )
                kv_pairs.append((layer, entry["key"], entry["value"]))
            return kv_pairs

        def _remove_io(tensor: gs.Variable, io_coll: list[gs.Variable]) -> int:
            for idx, io_tensor in enumerate(io_coll):
                if tensor is io_tensor:
                    io_coll.pop(idx)
                    return idx
            return -1

        def _concatenate_kv_input(
            layer: int,
            key_input: gs.Variable,
            value_input: gs.Variable,
            prefix: str,
        ):
            assert key_input.dtype == value_input.dtype
            assert list(key_input.shape) == kv_tensor_shape
            assert list(value_input.shape) == kv_tensor_shape
            key_consumers: list[gs.Node] = key_input.outputs
            value_consumers: list[gs.Node] = value_input.outputs

            base = combined_name_fmt.format(prefix=prefix, layer=layer)
            n_kv_heads = kv_tensor_shape[_H_DIM_AXIS]
            combined_shape = kv_tensor_shape.copy()
            combined_shape[_H_DIM_AXIS] *= 2
            combined_input = gs.Variable(
                name=f"{base}.key_value",
                dtype=key_input.dtype,
                shape=combined_shape
            )
            if not (kv_concat_axis := self._graph.tensors().get("kv_concat_axis")):
                kv_concat_axis = gs.Constant(
                    "kv_concat_axis",
                    np.array([_H_DIM_AXIS], dtype=np.int64),
                )
            if not (kv_inp_key_starts := self._graph.tensors().get(
                "kv_inp_key_starts"
            )):
                kv_inp_key_starts = gs.Constant(
                    "kv_inp_key_starts", np.array([0], dtype=np.int64)
                )
            if not (kv_inp_key_ends := self._graph.tensors().get(
                "kv_inp_key_ends"
            )):
                kv_inp_key_ends = gs.Constant(
                    "kv_inp_key_ends",
                    np.array([n_kv_heads], dtype=np.int64),
                )
            if not (kv_inp_value_starts := self._graph.tensors().get(
                "kv_inp_value_starts"
            )):
                kv_inp_value_starts = gs.Constant(
                    "kv_inp_value_starts",
                    np.array([n_kv_heads], dtype=np.int64),
                )
            if not (kv_inp_value_ends := self._graph.tensors().get(
                "kv_inp_value_ends"
            )):
                kv_inp_value_ends = gs.Constant(
                    "kv_inp_value_ends",
                    np.array([2 * n_kv_heads], dtype=np.int64),
                )
            key_slice: gs.Variable = self._graph.layer(
                name=f"{base}.key_slice",
                op="Slice",
                inputs=[
                    combined_input,
                    kv_inp_key_starts,
                    kv_inp_key_ends,
                    kv_concat_axis,
                ],
                outputs=[
                    gs.Variable(
                        name=f"{base}.key_from_combined",
                        dtype=key_input.dtype,
                        shape=key_input.shape,
                    )
                ],
            )[0]
            value_slice: gs.Variable = self._graph.layer(
                name=f"{base}.value_slice",
                op="Slice",
                inputs=[
                    combined_input,
                    kv_inp_value_starts,
                    kv_inp_value_ends,
                    kv_concat_axis,
                ],
                outputs=[
                    gs.Variable(
                        name=f"{base}.value_from_combined",
                        dtype=value_input.dtype,
                        shape=value_input.shape,
                    )
                ],
            )[0]

            rewire_consumers(key_consumers, key_input, key_slice)
            rewire_consumers(value_consumers, value_input, value_slice)
            key_input.outputs.clear()
            value_input.outputs.clear()
            insert_pos = _remove_io(key_input, self._graph.inputs)
            _remove_io(value_input, self._graph.inputs)
            if insert_pos >= 0:
                self._graph.inputs.insert(insert_pos, combined_input)
            else:
                self._graph.inputs.append(combined_input)

            self._logger.debug(
                "Combined KV input layer %d: '%s' + '%s' -> '%s'",
                layer,
                key_input.name,
                value_input.name,
                combined_input.name,
            )

        def _concatenate_kv_output(
            layer: int,
            key_output: gs.Variable,
            value_output: gs.Variable,
            prefix: str,
        ):
            assert key_output.dtype == value_output.dtype
            assert list(key_output.shape) == kv_tensor_shape
            assert list(value_output.shape) == kv_tensor_shape

            base = combined_name_fmt.format(prefix=prefix, layer=layer)
            combined_shape = kv_tensor_shape.copy()
            combined_shape[_H_DIM_AXIS] *= 2
            combined_tensor: gs.Variable = self._graph.layer(
                name=f"{base}_kv_concat",
                op="Concat",
                inputs=[key_output, value_output],
                outputs=[
                    gs.Variable(
                        name=f"{base}.key_value",
                        dtype=key_output.dtype,
                        shape=combined_shape,
                    )
                ],
                attrs={"axis": _H_DIM_AXIS},
            )[0]
            insert_pos = _remove_io(key_output, self._graph.outputs)
            _remove_io(value_output, self._graph.outputs)
            if insert_pos >= 0:
                self._graph.outputs.insert(insert_pos, combined_tensor)
            else:
                self._graph.outputs.append(combined_tensor)

            self._logger.debug(
                "Combined KV output layer %d: '%s' + '%s' -> '%s'",
                layer,
                key_output.name,
                value_output.name,
                combined_tensor.name,
            )

        input_pairs = _get_kv_pairs(self._graph.inputs, input_prefix)
        output_pairs = _get_kv_pairs(self._graph.outputs, output_prefix)
        self._logger.debug(
            "Combining KV tensors: %d input pairs, %d output pairs (axis=%d)",
            len(input_pairs),
            len(output_pairs),
            _H_DIM_AXIS,
        )
        for kv_info in input_pairs:
            _concatenate_kv_input(*kv_info, input_prefix)
        for kv_info in output_pairs:
            _concatenate_kv_output(*kv_info, output_prefix)
        self._graph = self._graph.cleanup(
            remove_unused_graph_inputs=True,
            remove_unused_node_outputs=True,
        ).toposort()
        return self

    def split_transformer_layers(
        self,
        split_at: int,
        num_layers: int,
        hidden_size: int,
    ) -> tuple[gs.Graph, gs.Graph]:
        """
        Split a combined-KV decoder into two graphs between layers ``split_at - 1`` and ``split_at``.

        Part A maps ``token_embedding``, ``position_ids`` and the caches of layers
        ``[0, split_at)`` to their updated caches and the residual stream after layer
        ``split_at - 1``. Part B maps that residual, ``position_ids`` and the remaining
        caches to their updated caches and ``last_hidden_states``.
        """
        if not 0 < split_at < num_layers:
            raise ValueError(f"split_at must be between 1 and {num_layers - 1}, got {split_at}")
        boundary = residual_layer_boundaries(self._graph, num_layers)[split_at - 1]
        # The partitions declare the boundary as one fp32 token of the residual stream.
        if boundary.dtype not in (None, np.float32) or boundary.shape not in (None, [1, 1, hidden_size]):
            raise ValueError(
                f"Layer boundary '{boundary.name}' is {boundary.dtype} {boundary.shape}, expected float32 [1, 1, {hidden_size}]"
            )
        boundary_name = boundary.name

        def partition(first_input: str, layers: range, last_output: str) -> gs.Graph:
            # Each partition gets its own independent graph copy.
            graph = self._graph.copy()
            tensors = graph.tensors()
            position_ids, boundary = tensors["position_ids"], tensors[boundary_name]
            position_ids.inputs.clear()
            position_ids.shape = [1, 1]
            boundary.shape, boundary.dtype = [1, 1, hidden_size], np.float32
            if first_input == boundary_name:
                boundary.inputs.clear()
            graph.inputs = [
                tensors[first_input],
                position_ids,
                *(tensors[f"past_key_values.{i}.key_value"] for i in layers),
            ]
            graph.outputs = [*(tensors[f"present.{i}.key_value"] for i in layers), tensors[last_output]]
            return graph.cleanup(remove_unused_graph_inputs=True, remove_unused_node_outputs=False).toposort()

        parts = (
            partition("token_embedding", range(split_at), boundary_name),
            partition(boundary_name, range(split_at, num_layers), "last_hidden_states"),
        )
        self._logger.info(
            "Split transformer at layer %d: part A layers 0-%d, part B layers %d-%d",
            split_at, split_at - 1, split_at, num_layers - 1,
        )
        return parts
