# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import onnx
import onnx_graphsurgeon as gs

from ..onnx import DimMatchType, FixedDimMapping, OnnxGraphEditor
from .arithmetic import (
    DecomposeLayerNormalization,
    DequantizeProjectionsMatMul,
    FoldScalarMatMul,
    RemoveIsNaN,
    RemoveRedundantCasts,
    ReplaceConstantDivWithMul,
    ReplaceInt64FloatCast,
)
from .artifacts import ComputeDequantizedLUT, ExtractConstantLUT, MaterializeTiedLMHead, SplitLMHead, TrimLMHeadVocab
from .conv import DecomposeStridedConv1D, FoldConvBatchNorm, WidenStridedDepthwiseConv
from .padding import AbsorbPadding, ReplacePadWithConcat, RewriteNegativePads
from .rnn import DecomposeBidirectionalRnn
from .shape import (
    BroadcastOpInputs,
    CollapseReshapeChain,
    CollapseUnrolledConcat,
    ConstantBroadcastPolicy,
    EliminateExpand,
    EliminateRank0Gather,
    EliminateSingletonGatherUnsqueeze,
    EliminateTranspose,
)
from .transformer import (
    AddCurrLenInput,
    CollapseGQABroadcast,
    CombineKVCacheMixin,
    ConvertToStaticIndex,
    GroupQueryHeads,
    MaskFutureAttentionScores,
    PrecomputeRotaryTables,
    ReadOnlyKVCache,
    ReplaceDynamicKVCache,
    ReplaceLegacyRotaryCache,
    RetargetCrossAttnKeyLayout,
)
from .custom_ops import (
    ReplaceGroupQueryAttention,
    ReplaceSimplifiedLayerNorm,
    ReplaceSkipSimplifiedLayerNorm,
)


class CommonGraphEditsMixin:
    """
    Mixin providing convenience methods for common graph edits.
    
    Must be used with OnnxGraphEditor (defines self._graph, self._graph_name, 
    self._export_dtype, self.apply_edit).
    """

    def fix_io(
        self,
        seq_len: int,
        dims: list[FixedDimMapping] | None = None,
        *,
        chunk_len: int | None = 1,
        batch_dim: str = "batch_size",
        seq_len_dim: str = "sequence_length",
        past_seq_len_dim: str = "past_sequence_length",
    ):
        """Fix the batch, chunk and past-length dims of a decoder's I/O, plus any extra ``dims``."""
        if chunk_len is None:
            for inp in self._graph.inputs:
                if inp.name == "position_ids":
                    inp.shape = [1, 1]
                    from .transformer import _sequence_offsets
                    from ..onnx import rewire_consumers
                    tokens = next(t for t in self._graph.inputs if t.name in ("input_ids", "inputs_embeds", "token_embedding"))
                    users = list(inp.outputs)
                    _, offsets = _sequence_offsets(self._graph, tokens, "position_sequence", axis=1)
                    positions = self._graph.layer(name="position_sequence_values", op="Add", inputs=[inp, offsets],
                        outputs=[gs.Variable("position_sequence_values", dtype=inp.dtype, shape=[1, "sequence_length"])])[0]
                    rewire_consumers(users, inp, positions)
        self.fix_io_dims([
            FixedDimMapping(batch_dim, DimMatchType.EXACT, 1),
            FixedDimMapping(seq_len_dim, DimMatchType.EXACT, "sequence_length" if chunk_len is None else chunk_len),
            FixedDimMapping(past_seq_len_dim, DimMatchType.CONTAINS, seq_len),
            *(dims or []),
        ])
        return self

    def replace_dynamic_kv_cache(self, cur_len, max_tokens, chunk_len: int | None = 1):
        self.apply_edit(ReplaceDynamicKVCache(self._graph, self._graph_name, cur_len, max_tokens, chunk_len))
        return self

    def mask_future_attn_scores(self, cur_len, max_tokens, chunk_len: int | None = 1):
        self.apply_edit(MaskFutureAttentionScores(self._graph, self._graph_name, cur_len, max_tokens, self._export_dtype, chunk_len))
        return self

    def add_curr_len_input(self, cur_len):
        self.apply_edit(AddCurrLenInput(self._graph, self._graph_name, cur_len))
        return self

    def decompose_layer_normalization(self, enabled: bool = True):
        self.apply_edit(
            DecomposeLayerNormalization(self._graph, self._graph_name, enabled=enabled)
        )
        return self

    def convert_to_static_index(self, chunk_len: int | None = 1):
        self.apply_edit(ConvertToStaticIndex(self._graph, self._graph_name, chunk_len))
        return self

    def replace_simplified_layer_norm(self):
        self.apply_edit(ReplaceSimplifiedLayerNorm(self._graph, self._graph_name))
        return self

    def replace_skip_simplified_layer_norm(self):
        self.apply_edit(ReplaceSkipSimplifiedLayerNorm(self._graph, self._graph_name))
        return self

    def replace_group_query_attention(self, num_heads, kv_num_heads, head_dim):
        self.apply_edit(ReplaceGroupQueryAttention(self._graph, self._graph_name, num_heads, kv_num_heads, head_dim))
        return self

    def dequantize_projections_matmul(self, hidden_size, vocab_size):
        self.apply_edit(DequantizeProjectionsMatMul(self._graph, self._graph_name, hidden_size, vocab_size, self._export_dtype))
        return self

    def remove_isNaN(self):
        self.apply_edit(RemoveIsNaN(self._graph, self._graph_name))
        return self

    def remove_redundant_casts(
        self
    ):
        self.apply_edit(RemoveRedundantCasts(self._graph, self._graph_name))
        return self

    def fold_scalar_matmul(self):
        self.apply_edit(FoldScalarMatMul(self._graph, self._graph_name))
        return self
    
    def replace_constant_div_with_mul(self):
        self.apply_edit(ReplaceConstantDivWithMul(self._graph, self._graph_name, self._export_dtype))
        return self

    def replace_int64_float_cast(self, max_int: int):
        self.apply_edit(ReplaceInt64FloatCast(self._graph, self._graph_name, max_int))
        return self

    def broadcast_op_inputs(self, ops, output_idx=0, inputs_idx=None, constants_policy=ConstantBroadcastPolicy.SKIP):
        self.apply_edit(BroadcastOpInputs(self._graph, self._graph_name, ops, output_idx, inputs_idx, constants_policy))
        return self

    def extract_token_embeddings(self, hidden_size, vocab_size, save_to, inp_name="token_embedding"):
        self.apply_edit(ExtractConstantLUT(self._graph, self._graph_name, (vocab_size, hidden_size), save_to, inp_name))
        return self

    def compute_dequant_embeddings(self, save_to):
        self.apply_edit(ComputeDequantizedLUT(self._graph, self._graph_name, save_to, self._export_dtype))

    def eliminate_expands(self, ops: list[str]):
        self.apply_edit(EliminateExpand(self._graph, self._graph_name, ops))
        return self

    def eliminate_transposes(self):
        self.apply_edit(EliminateTranspose(self._graph, self._graph_name))
        return self

    def collapse_reshape_chains(self):
        self.apply_edit(CollapseReshapeChain(self._graph, self._graph_name))
        return self

    def retarget_cross_attn_key_layout(self):
        self.apply_edit(RetargetCrossAttnKeyLayout(self._graph, self._graph_name))
        return self

    def collapse_gqa_broadcast(self):
        self.apply_edit(CollapseGQABroadcast(self._graph, self._graph_name))
        return self

    def group_query_heads(self, num_heads: int, num_kv_heads: int, head_dim: int, chunk_len: int | None = 1):
        self.apply_edit(GroupQueryHeads(self._graph, self._graph_name, num_heads, num_kv_heads, head_dim, chunk_len))
        return self

    def read_only_kv_cache(self, num_heads: int, num_kv_heads: int, head_dim: int, chunk_len: int = 1, sliding_window: int | None = None, sliding_layers: frozenset[int] = frozenset(), ring_buffer: bool = False):
        self.apply_edit(ReadOnlyKVCache(self._graph, self._graph_name, num_heads, num_kv_heads, head_dim, chunk_len, sliding_window, sliding_layers, ring_buffer))
        return self

    def precompute_rotary_tables(self, max_positions: int):
        self.apply_edit(PrecomputeRotaryTables(self._graph, self._graph_name, max_positions))
        return self

    def replace_legacy_rotary_cache(self, max_len: int):
        self.apply_edit(ReplaceLegacyRotaryCache(self._graph, self._graph_name, max_len))
        return self

    def materialize_tied_lm_head(self, output_name="logits"):
        self.apply_edit(MaterializeTiedLMHead(self._graph, self._graph_name, output_name))
        return self

    def trim_lm_head_vocab(self, kept_token_ids, save_lut=None, output_name="logits", include_argmax=False):
        self.apply_edit(TrimLMHeadVocab(self._graph, self._graph_name, kept_token_ids, output_name, save_lut, include_argmax))
        return self

    def split_lm_head(self, save_to, output_name="logits", hidden_states_name="last_hidden_states"):
        self.apply_edit(SplitLMHead(self._graph, self._graph_name, save_to, output_name, hidden_states_name))
        return self

    def eliminate_rank0_gather(self):
        self.apply_edit(EliminateRank0Gather(self._graph, self._graph_name))
        return self

    def eliminate_singleton_gather_unsqueeze(self):
        self.apply_edit(EliminateSingletonGatherUnsqueeze(self._graph, self._graph_name))
        return self

    def rewrite_negative_pads(self):
        self.apply_edit(RewriteNegativePads(self._graph, self._graph_name))
        return self

    def absorb_padding(self):
        self.apply_edit(AbsorbPadding(self._graph, self._graph_name))
        return self

    def replace_pad_with_concat(self):
        self.apply_edit(ReplacePadWithConcat(self._graph, self._graph_name))
        return self

    def widen_strided_depthwise_conv(self, bus_width_bytes: int = 72, sg_groups_max: int = 4):
        self.apply_edit(
            WidenStridedDepthwiseConv(
                self._graph, self._graph_name, bus_width_bytes, sg_groups_max
            )
        )
        return self

    def decompose_strided_conv1d(self):
        self.apply_edit(DecomposeStridedConv1D(self._graph, self._graph_name))
        return self

    def decompose_bidirectional_rnn(self, max_chunk_len: int | None = None):
        self.apply_edit(
            DecomposeBidirectionalRnn(self._graph, self._graph_name, max_chunk_len)
        )
        return self

    def collapse_unrolled_concat(self, min_fanin: int = 32):
        self.apply_edit(
            CollapseUnrolledConcat(self._graph, self._graph_name, min_fanin)
        )
        return self

    def fold_conv_batchnorm(self):
        self.apply_edit(FoldConvBatchNorm(self._graph, self._graph_name))
        return self


class DecoderGraphEditor(OnnxGraphEditor, CommonGraphEditsMixin, CombineKVCacheMixin):
    """Graph editor for a decoder-only LLM exported as a single ``model`` graph."""

    def __init__(self, graph: gs.Graph, export_dtype: onnx.TensorProto.DataType | None = None, **editor_kwargs):
        super().__init__(graph, "model", export_dtype, **editor_kwargs)
