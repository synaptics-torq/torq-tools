# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import version_converter
from onnx.external_data_helper import (
    convert_model_to_external_data,
    load_external_data_for_model,
)
import onnx_graphsurgeon as gs
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from transformers import AutoConfig

from ...model_export.vocab_trimming import build_trimmed_vocab_spec
from . import DEFAULT_HF_REPO, QWEN_MODELS, add_qwen_export_args
from ._inference import QwenDynamic, QwenStatic
from ...graph_edit.edits import DecoderGraphEditor, PrecomputeRotaryTables, ReplaceLegacyRotaryCache
from ...graph_edit.harness import EditSpec, GraphEditHarness, ctx, render_graph_edit_plan
from ...utils.compile import (
    export_torq as compile_torq_model,
)
from torq.lab.model_tools.dtype_conversion.onnx import (
    FP32Converter,
    Int64Converter,
)
from torq.lab.quantization.onnx.weights import (
    QuantizationConfig,
    WeightQuantizer,
)
from ...model_export.hf import (
    hf_download_source_model,
    optimum_export_onnx,
)
from ...model_export.onnx import (
    ORTOptimizerConfig,
    OnnxModelExporterBase,
)
from ...model_export.validation import validate_long_context
from ...utils.logging import configure_logging


# Trimmed LM-head vocab is padded to a multiple of this (see _patch_static_model).
VOCAB_PAD_MULTIPLE = 64

class _QwenLargeModelConverterMixin:
    """
    Dtype conversion path for Qwen's multi-gigabyte external-data ONNX model.

    The shared dtype converter performs ONNX in-memory shape inference before
    and after conversion. Qwen3-0.6B exceeds protobuf's serialization limit
    when that path is used.

    Qwen's static model has already passed strict static-shape verification,
    so conversion can operate directly on the GraphSurgeon graph. Path-based
    shape inference is performed after the converted model is saved.
    """

    def convert_model(
        self,
        input_model: onnx.ModelProto,
    ) -> onnx.ModelProto:
        root, *subgraphs = self._collect_all_graphs(
            gs.import_onnx(input_model)
        )

        for graph in subgraphs:
            self._fold_literal_constants(graph)
            self._convert_graph(graph)
            self._update_inputs(graph)
            self._update_outputs(graph)
            self._check_conversion(graph)

        self._fold_literal_constants(root)
        self._convert_graph(root)
        self._update_inputs(root)
        self._update_outputs(root)
        self._check_conversion(root)

        converted_model = gs.export_onnx(root)
        converted_model.ir_version = input_model.ir_version

        return converted_model


class _QwenFP32Converter(
    _QwenLargeModelConverterMixin,
    FP32Converter,
):
    pass


class _QwenInt64Converter(
    _QwenLargeModelConverterMixin,
    Int64Converter,
):
    pass

class _QwenDQLOnlyQuantizer(WeightQuantizer):
    """Keep a valid FP32 activation graph after inserting quantized weights."""

    def _convert_non_weight_to_bf16(self, model) -> None:
        # The quantizer emits BF16 scales. Keep their rounded values but promote
        # their type so DQL still feeds the FP32 MatMul in this separate stage.
        # Qwen's large-model-safe dtype conversion runs afterward when requested.
        for tensor in model.graph.initializer:
            if tensor.data_type == onnx.TensorProto.BFLOAT16:
                values = onnx.numpy_helper.to_array(tensor).astype(np.float32)
                tensor.CopyFrom(onnx.numpy_helper.from_array(values, tensor.name))


class QwenModelExporter(OnnxModelExporterBase):
    """Export Qwen models to static ONNX and Torq artifacts."""

    def __init__(
        self,
        static_models: bool = True,
        *,
        hf_repo: str = DEFAULT_HF_REPO,
        hf_repo_subdir: str | os.PathLike | None = None,
        max_gen_tokens: int = 256,
        batch_prefill: bool = False,
        batch_prefill_sizes: tuple[int, ...] | None = None,
        models_dir: str | os.PathLike = "models",
        onnx_source_dir: str | os.PathLike | None = None,
        show_model_info: bool = False,
        convert_dtypes: bool = False,
        split_lm_head: bool = False,
        split_model: bool = False,
        weight_quantization: str | None = None,
        gptq_checkpoint: str | os.PathLike | None = None,
    ):
        self._hf_repo = hf_repo
        self._hf_repo_subdir = hf_repo_subdir
        self._max_gen_tokens = max_gen_tokens
        self._onnx_source_dir = onnx_source_dir
        # Splitting the transformer always splits off the LM head as well.
        self._split_lm_head = split_lm_head or split_model
        self._split_model = split_model
        self._weight_quantization = weight_quantization
        self._gptq_checkpoint = (
            Path(gptq_checkpoint) if gptq_checkpoint else None
        )

        if self._split_lm_head and not static_models:
            raise ValueError(
                "`--split-model` / `--split-lm-head` are currently supported "
                "only for static Qwen exports"
            )

        if self._weight_quantization is not None and not self._split_lm_head:
            raise ValueError(
                "`--weight-quantization` currently requires `--split-model` "
                "or `--split-lm-head`"
            )

        if self._gptq_checkpoint is not None and self._weight_quantization != "int4":
            raise ValueError(
                "`--gptq-checkpoint` requires `--weight-quantization int4`"
            )

        if self._onnx_source_dir:
            local_config_dir = Path(self._onnx_source_dir)
        else:
            local_config_dir = None

        if (
            local_config_dir is not None
            and (local_config_dir / "config.json").exists()
        ):
            self._config = AutoConfig.from_pretrained(
                local_config_dir,
                local_files_only=True,
            )
        else:
            try:
                self._config = AutoConfig.from_pretrained(
                    self._hf_repo,
                    local_files_only=True,
                )
            except OSError:
                self._config = AutoConfig.from_pretrained(self._hf_repo)

        super().__init__(
            "fp32",
            static_models,
            self._config,
            Path(models_dir) / self._hf_repo,
            show_model_info=show_model_info,
            convert_dtypes=convert_dtypes,
            batch_prefill=batch_prefill,
            batch_prefill_sizes=batch_prefill_sizes,
            opt_configs={
                "model": ORTOptimizerConfig(
                    num_heads=self._config.num_attention_heads,
                    hidden_size=self._config.hidden_size,
                )
            },
        )

    def _setup_dirs(self) -> list[Path]:
        if (
            self._onnx_source_dir
            and Path(self._onnx_source_dir).exists()
        ):
            onnx_dir = Path(self._onnx_source_dir)
        else:
            onnx_dir = self._models_dir / "source" / self._model_dtype
            onnx_dir.mkdir(parents=True, exist_ok=True)

            try:
                hf_download_source_model(
                    self._hf_repo,
                    "model.onnx",
                    onnx_dir,
                    subfolder=self._hf_repo_subdir,
                    peripheral_files=[
                        "config.json",
                        "generation_config.json",
                        "special_tokens_map.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                    ],
                )
                self._logger.info(
                    "Downloaded Qwen ONNX model from %s",
                    self._hf_repo,
                )
            except Exception:
                optimum_export_onnx(
                    onnx_dir,
                    self._hf_repo,
                    self._model_dtype,
                    ["model.onnx"],
                    opt_level=None,
                )
                self._logger.info(
                    "Exported %s to ONNX at '%s'",
                    self._hf_repo,
                    onnx_dir,
                )

            if self._hf_repo_subdir:
                onnx_dir /= Path(self._hf_repo_subdir)

        export_dir = (
            self._models_dir
            / "export"
            / "onnx"
            / self._model_dtype
            / ("static" if self._static_models else "dynamic")
        )

        convert_dir = (
            self._models_dir
            / "export"
            / "onnx"
            / "converted"
            / ("static" if self._static_models else "dynamic")
        )

        torq_dir = (
            self._models_dir
            / "export"
            / "torq"
            / ("converted" if self._convert_dtypes else self._model_dtype)
            / ("static" if self._static_models else "dynamic")
        )

        return onnx_dir, export_dir, export_dir.parent.parent / "quantized" / export_dir.name, convert_dir, torq_dir

    def _load_onnx(self) -> dict[str, onnx.ModelProto]:
        model_path = self._onnx_dir / "model.onnx"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Expected Qwen model at '{model_path}'"
            )

        model = onnx.load(model_path)
        original_ir_version = model.ir_version

        graph = gs.import_onnx(model)
        graph.name = "main"

        graph.cleanup(
            remove_unused_graph_inputs=True,
            remove_unused_node_outputs=True,
        ).toposort()

        model = gs.export_onnx(graph)
        model.ir_version = original_ir_version

        return {"model": model}
    
    def optimize_model(self,
        model_path: str | os.PathLike,
        opt_config,
    ) -> None:
        """
        Skip ONNX Runtime optimization for the initial Qwen exporter.

        ONNX Runtime currently reloads and saves the complete multi-gigabyte
        Qwen model as one protobuf message, which exceeds the serialization
        limit. The static graph will be tested without this optional stage.
        """
        del model_path, opt_config
        self._logger.info(
            "(model) Skipping ONNX Runtime optimization for large external-data model"
        )

    def graph_edit_blocks(self) -> dict[str, list[EditSpec]]:
        head_dim = getattr(self._config, "head_dim", None) or (
            self._config.hidden_size // self._config.num_attention_heads
        )
        attention_args = (
            self._config.num_attention_heads,
            self._config.num_key_value_heads,
            head_dim,
        )
        blocks = {}
        if self._static_models:
            blocks["model.static"] = [
                EditSpec("RemoveRedundantCasts"),
                EditSpec("ReplaceLegacyRotaryCache", (self._max_gen_tokens,)),
            ]
            blocks["model.static (KV cache)"] = [
                EditSpec("ReplaceDynamicKVCache", (ctx("cur_len"), self._max_gen_tokens, self._prefill_chunk_len)),
                EditSpec("MaskFutureAttentionScores", (ctx("cur_len"), self._max_gen_tokens, self._onnx_export_dtype, self._prefill_chunk_len)),
                EditSpec("AddCurrLenInput", (ctx("cur_len"),)),
                EditSpec("ConvertToStaticIndex", (self._prefill_chunk_len,)),
            ]
        if self._split_lm_head:
            blocks["model.patch (embeddings)"] = [EditSpec(
                "ExtractConstantLUT",
                ((self._config.vocab_size, self._config.hidden_size), ctx("embeddings_path"), "token_embedding"),
            )]
        blocks["model.patch"] = [
            *([EditSpec("ResolveAttentionReshape")] if self._symbolic_prefill else []),
            EditSpec("PrecomputeRotaryTables", (self._max_gen_tokens,)),
            EditSpec("EliminateTranspose"),
            EditSpec("CollapseReshapeChain"),
            EditSpec("FoldScalarMatMul"),
        ]
        if self._split_lm_head:
            blocks["model.patch (vocabulary)"] = [
                EditSpec("MaterializeTiedLMHead"),
                EditSpec("TrimLMHeadVocab", (ctx("kept_token_ids"), "logits", ctx("token_id_lut_path"))),
            ]
            blocks["model.patch (LM head)"] = ([EditSpec("TakeLastToken")] if self._symbolic_prefill else []) + [EditSpec("SplitLMHead", (ctx("lm_head_path"),))]
        attention = [EditSpec("RemoveIsNaN")]
        if self._static_models:
            attention.append(EditSpec("GroupQueryHeads", (*attention_args, self._prefill_chunk_len)))
            attention.append(EditSpec("ReadOnlyKVCache", (*attention_args, self._prefill_chunk_len)))
            if self._symbolic_prefill:
                attention.append(EditSpec("ResolveAttentionReshape"))
        blocks["model.patch (attention)"] = attention
        if self._split_lm_head:
            blocks["transformer.convert"] = [EditSpec("SplitRotarySlices")]
        return blocks

    def _make_model_static(
        self,
        model: onnx.ModelProto,
    ) -> onnx.ModelProto:
        """Replace Qwen dynamic dimensions and decoder state with static forms."""

        graph = gs.import_onnx(model)

        editor = DecoderGraphEditor(
            graph,
            self._onnx_export_dtype,
            **self._editor_dump_kwargs(self._export_path_for_component("model")),
        )

        editor.fix_io(self._max_gen_tokens, chunk_len=self._prefill_chunk_len)
        blocks = self.graph_edit_blocks()
        editor.apply_specs(blocks["model.static"], self._harness)
        graph = editor.graph

        position_ids = next(
            (
                graph_input
                for graph_input in graph.inputs
                if graph_input.name == "position_ids"
            ),
            None,
        )

        if position_ids is None:
            position_ids = gs.Variable(
                "position_ids",
                dtype=np.int64,
                shape=[1, 1],
            )
            graph.inputs.append(position_ids)
        else:
            position_ids.dtype = np.int64
            position_ids.shape = [1, 1]

        # Reshape, not Squeeze: Torch-MLIR crashes folding this Squeeze after int32 conversion.
        current_length = graph.layer(
            name="current_len_to_1d",
            op="Reshape",
            inputs=[position_ids, np.array([1], dtype=np.int64)],
            outputs=[
                gs.Variable(
                    "position_ids_squeezed",
                    dtype=np.int64,
                    shape=[1],
                )
            ],
        )[0]

        editor.apply_specs(
            blocks["model.static (KV cache)"], self._harness,
            {"cur_len": current_length},
        )

        editor.freeze_shape_seeds()

        static_model = editor.to_onnx(
            override_ir=model.ir_version,
        )

        convert_model_to_external_data(
            static_model,
            all_tensors_to_one_file=True,
            location="model.onnx_data",
            size_threshold=1024,
            convert_attribute=False,
        )

        return static_model

    def _patch_static_model(
        self,
        model_path: str | os.PathLike,
    ) -> None:
        model = onnx.load(model_path)

        editor = DecoderGraphEditor.from_onnx(
            model,
            self._onnx_export_dtype,
            **self._editor_dump_kwargs(Path(model_path)),
        )

        blocks = self.graph_edit_blocks()
        hidden_size = self._config.hidden_size
        # Qwen2/Qwen2.5 configs do not define head_dim.
        head_dim = getattr(self._config, "head_dim", None) or (
            hidden_size // self._config.num_attention_heads
        )

        if self._split_lm_head:
            embeddings_npy = (
                Path(model_path).parent / "token_embeddings.npy"
            )

            editor.apply_specs(
                blocks["model.patch (embeddings)"], self._harness,
                {"embeddings_path": embeddings_npy},
            )

            token_embedding = editor.graph.tensors()["token_embedding"]
            token_embedding.dtype = np.float32
            token_embedding.shape = [1, "sequence_length" if self._symbolic_prefill else 1, hidden_size]

            editor.reorder_graph_input(
                "token_embedding",
                0,
            )

            self._logger.info(
                "(model) Extracted Qwen token embeddings to '%s'",
                str(embeddings_npy),
            )

        if self._static_models:
            editor.combine_kv_io_tensors(
                [
                    1,
                    self._config.num_key_value_heads,
                    self._max_gen_tokens,
                    head_dim,
                ]
            )
        editor.apply_specs(blocks["model.patch"], self._harness)

        if self._split_lm_head:
            tokenizer_path = (
                Path(model_path).parent / "tokenizer.json"
            )

            config_path = (
                Path(model_path).parent / "config.json"
            )

            tokenizer = Tokenizer.from_file(
                str(tokenizer_path)
            )

            tokenizer_json = json.loads(
                tokenizer_path.read_text()
            )

            config_json = json.loads(
                config_path.read_text()
            )

            spec = build_trimmed_vocab_spec(
                tokenizer,
                tokenizer_json,
                config_json,
                selected_groups=("latin", "punct", "digits"),
                byte_fallback=True,
            )

            token_id_lut_path = (
                Path(model_path).parent / "token_id_lut.npy"
            )

            kept_token_ids = (
                list(spec.kept_model_ids)
                + list(spec.extra_token_ids)
            )

            # Pad the compact vocab with repeats of the last kept token: an
            # odd INT4 LM head width puts tile rows mid-byte, which Torq
            # cannot DMA. Repeated columns map back to the same token ID.
            kept_token_ids += [kept_token_ids[-1]] * (
                -len(kept_token_ids) % VOCAB_PAD_MULTIPLE
            )

            editor.apply_specs(
                blocks["model.patch (vocabulary)"], self._harness,
                {
                    "kept_token_ids": np.array(kept_token_ids, dtype=np.int64),
                    "token_id_lut_path": token_id_lut_path,
                },
            )

            lm_head_path = (
                Path(model_path).parent / "lm_head.onnx"
            )

            lm_head_matmul = next(
                node
                for node in editor.graph.nodes
                if node.op == "MatMul"
                and node.outputs
                and node.outputs[0].name == "logits"
            )

            lm_head_matmul.inputs[0].dtype = np.float32
            lm_head_matmul.inputs[0].shape = [1, "sequence_length" if self._symbolic_prefill else 1, hidden_size]

            editor.apply_specs(
                blocks["model.patch (LM head)"], self._harness,
                {"lm_head_path": lm_head_path},
            )

            self._export_paths["lm_head"] = lm_head_path

            self._logger.info(
                "(lm_head) Saved Qwen trimmed LM head to '%s' "
                "(%d tokens, padded to %d)",
                str(lm_head_path),
                spec.trimmed_vocab_size,
                len(kept_token_ids),
            )

        # The IsNaN guard between Softmax and the context MatMul hides the attention pattern.
        editor.apply_specs(blocks["model.patch (attention)"], self._harness)

        editor.reorder_graph_input("position_ids", 1)

        editor.freeze_shape_seeds()

        if self._split_model:
            split_dir = Path(model_path).parent

            num_layers = self._config.num_hidden_layers

            part_a_graph, part_b_graph = (
                editor.split_transformer_layers(
                    split_at=num_layers // 2,
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                )
            )

            part_a_path = (
                split_dir / "transformer_part_A.onnx"
            )

            part_b_path = (
                split_dir / "transformer_part_B.onnx"
            )

            part_a_model = gs.export_onnx(part_a_graph)
            part_b_model = gs.export_onnx(part_b_graph)

            part_a_model.ir_version = model.ir_version
            part_b_model.ir_version = model.ir_version

            onnx.save(
                part_a_model,
                part_a_path,
            )

            onnx.save(
                part_b_model,
                part_b_path,
            )

            self._export_paths["transformer_part_A"] = (
                part_a_path
            )

            self._export_paths["transformer_part_B"] = (
                part_b_path
            )

            self._logger.info(
                "(split) Saved transformer Part A to '%s'",
                str(part_a_path),
            )

            self._logger.info(
                "(split) Saved transformer Part B to '%s'",
                str(part_b_path),
            )

        patched_model = editor.to_onnx(
            override_ir=model.ir_version,
        )

        patched_model = self.check_model(patched_model)

        convert_model_to_external_data(
            patched_model,
            all_tensors_to_one_file=True,
            location="model.onnx_data",
            size_threshold=1024,
            convert_attribute=False,
        )

        external_data_path = Path(model_path).parent / "model.onnx_data"

        if external_data_path.exists():
            external_data_path.unlink()

        onnx.save_model(
            patched_model,
            model_path,
        )

    def _load_gptq_weights(self, matmul_info, lut_path: Path) -> dict:
        """Load the GPTQ INT4 weights for ``matmul_info`` (by MatMul node name).

        The vocabulary-trimmed LM head keeps the columns in ``lut_path``.
        """
        try:
            from torq.lab.quantization.onnx.weights import load_gptq_weights
        except ImportError as error:
            raise RuntimeError(
                "GPTQ weights need a torq-compiler Python package with "
                "torq.lab.quantization.onnx.weights.load_gptq_weights; this "
                "one does not have it. Export with --no-gptq for round-to-"
                "nearest INT4 weights."
            ) from error

        return load_gptq_weights(
            self._gptq_checkpoint,
            matmul_info,
            lm_head_column_index=(
                np.load(lut_path) if lut_path.exists() else None
            ),
        )

    def _upgrade_opset(
        self,
        model: onnx.ModelProto,
        target_opset: int,
    ) -> onnx.ModelProto:
        """Convert the default-domain opset with the ONNX version converter."""

        current = next(
            (
                entry.version
                for entry in model.opset_import
                if entry.domain in ("", "ai.onnx")
            ),
            target_opset,
        )

        if current >= target_opset:
            return model

        converted = version_converter.convert_version(model, target_opset)

        self._logger.info(
            "(ONNX-convert) Upgraded opset %d -> %d",
            current,
            target_opset,
        )

        return converted

    def _save_large_external_model(
        self,
        model: onnx.ModelProto,
        model_path: str | os.PathLike,
    ) -> None:
        """
        Save a large Qwen model using one external-data file.

        Remove any previous external-data file before saving so ONNX does not
        append new tensor data to stale contents.
        """

        model_path = Path(model_path)

        # Newer onnx releases default to IR 13, which older importers (e.g.
        # the IREE ONNX importer's onnx checker) reject. Opset 21 needs IR 10.
        model.ir_version = min(model.ir_version, 10)

        external_data_name = f"{model_path.name}_data"

        convert_model_to_external_data(
            model,
            all_tensors_to_one_file=True,
            location=external_data_name,
            size_threshold=1024,
            convert_attribute=False,
        )

        external_data_path = (
            model_path.parent / external_data_name
        )

        if external_data_path.exists():
            external_data_path.unlink()

        onnx.save_model(
            model,
            model_path,
        )

    def _finalize_static_shapes(
        self,
        model_path: str | os.PathLike,
    ) -> None:
        """
        Resolve Qwen internal static shapes using path-based ONNX inference.

        Qwen3-0.6B is too large for ONNX's in-memory shape inference because
        its weights are stored as multi-gigabyte external data.

        A two-pass process is required:

        1. Run path-based ONNX shape inference so intermediate tensor metadata
           becomes available.
        2. Reload the inferred graph without loading external weights and
           materialize statically-computable Expand/Slice shape expressions.
        3. Run path-based shape inference again so the rewritten graph
           propagates concrete shapes through all downstream tensors.

        This avoids in-memory protobuf serialization while still producing a
        graph that passes Torq's strict static-shape verification.
        """

        model_path = Path(model_path)

        first_inferred_path = model_path.with_name(
            f"{model_path.stem}_shape_pass1.onnx"
        )

        resolved_path = model_path.with_name(
            f"{model_path.stem}_shape_resolved.onnx"
        )

        final_inferred_path = model_path.with_name(
            f"{model_path.stem}_shape_final.onnx"
        )

        try:
            self._logger.info(
                "(model) Running first path-based shape inference pass..."
            )

            onnx.shape_inference.infer_shapes_path(
                model_path,
                first_inferred_path,
                data_prop=True,
            )

            inferred_model = onnx.load(
                first_inferred_path,
                load_external_data=False,
            )

            editor = DecoderGraphEditor.from_onnx(
                inferred_model,
                self._onnx_export_dtype,
            )

            editor.freeze_shape_seeds()

            resolved_model = editor.to_onnx(
                override_ir=inferred_model.ir_version,
            )

            onnx.save(
                resolved_model,
                resolved_path,
            )

            self._logger.info(
                "(model) Running final path-based shape inference pass..."
            )

            onnx.shape_inference.infer_shapes_path(
                resolved_path,
                final_inferred_path,
                data_prop=True,
            )

            os.replace(
                final_inferred_path,
                model_path,
            )

        finally:
            for temporary_path in (
                first_inferred_path,
                resolved_path,
                final_inferred_path,
            ):
                if temporary_path.exists():
                    temporary_path.unlink()
    
    def check_model(self, model: onnx.ModelProto,) -> onnx.ModelProto:
        """
        Return the model without in-memory shape inference.

        Qwen3-0.6B uses external ONNX weight data and is too large to
        serialize through ONNX's in-memory shape-inference API.
        Path-based validation will be performed after the model is saved.
        """
        return model

    def make_static(self) -> None:
        self._logger.info("(model) Making Qwen graph static...")

        self._components["model"] = self.check_model(
            self._components["model"]
        )

        self._components["model"] = self._make_model_static(
            self._components["model"]
        )

    def apply_post_static_patches(
        self,
        model_path: str | os.PathLike,
        _,
    ) -> None:
        self._copy_runtime_assets(
            Path(model_path).parent,
            self._onnx_dir,
            include_npy_data=False,
        )

        self._patch_static_model(model_path)

        if not self._symbolic_prefill:
            self._finalize_static_shapes(model_path)

    def validate_onnx(self, n_iters: int = 3) -> None:
        prompts = [
            "Hello",
            "What is machine learning?",
            "Write one sentence about embedded systems.",
        ]

        n_threads = os.cpu_count()

        if self._static_models:
            runner = QwenStatic.from_onnx(
                self._export_paths["model"],
                max_gen_tokens=self._max_gen_tokens,
                n_threads=n_threads,
                repo_id=self._hf_repo,
                combined_kv_io=True,
            )
        else:
            runner = QwenDynamic.from_onnx(
                self._export_paths["model"],
                max_gen_tokens=self._max_gen_tokens,
                n_threads=n_threads,
                repo_id=self._hf_repo,
            )

        reference_runner = QwenDynamic.from_onnx(
            self._onnx_dir / "model.onnx",
            max_gen_tokens=self._max_gen_tokens,
            n_threads=n_threads,
            repo_id=self._hf_repo,
        )

        for iteration, prompt in enumerate(prompts[:n_iters]):
            generated_output = runner.run(prompt)
            reference_output = reference_runner.run(prompt)

            minimum_length = min(
                len(generated_output),
                len(reference_output),
            )

            if (
                generated_output[:minimum_length]
                != reference_output[:minimum_length]
            ):
                result = (
                    "Validation failed.\n"
                    f"Expected:\n{reference_output}\n"
                    f"Generated:\n{generated_output}"
                )
            else:
                result = "Validation successful: outputs match"

                if len(generated_output) != len(reference_output):
                    result += (
                        " for their common prefix "
                        f"({len(generated_output)} vs "
                        f"{len(reference_output)} characters)"
                    )

            self._logger.info(
                "(ONNX-validation) Iteration %d: %s",
                iteration,
                result,
            )
        if self._static_models:
            validate_long_context(self._logger, runner, reference_runner, self._max_gen_tokens)

    def _infer_converted_shapes(
        self,
        model_path: str | os.PathLike,
    ) -> None:
        """Run large-model-safe path-based shape inference."""

        model_path = Path(model_path)

        inferred_path = model_path.with_name(
            f"{model_path.stem}_inferred.onnx"
        )

        try:
            onnx.shape_inference.infer_shapes_path(
                model_path,
                inferred_path,
                data_prop=True,
            )

            os.replace(
                inferred_path,
                model_path,
            )

        finally:
            if inferred_path.exists():
                inferred_path.unlink()

    def weight_quantize_models(self):
        """Write quantized weights independently of activation/IO dtype conversion."""
        self._prepare()
        if self._quantize_dir.exists():
            shutil.rmtree(self._quantize_dir)
        self._quantize_dir.mkdir(parents=True, exist_ok=True)
        self._write_compile_flags_snapshot(self._quantize_dir)
        source_dir = self._export_paths["model"].parent
        for comp, model_path in list(self._export_paths.items()):
            quantized_model_path = self._quantize_dir / model_path.name
            inferred = model_path.with_name(model_path.stem + "_weight_inferred.onnx")
            try:
                onnx.shape_inference.infer_shapes_path(model_path, inferred, data_prop=True)
                fp32_model = self._upgrade_opset(onnx.load(inferred, load_external_data=False), 21)
                load_external_data_for_model(fp32_model, str(model_path.parent))
            finally:
                inferred.unlink(missing_ok=True)
            # Quantize supported split-component MatMul weights to INT8/INT4
            # DQL before the Qwen-specific BF16/int32 conversion pipeline.
            # Without the A/B split, model.onnx is the whole transformer.
            quantized_components = {
                "transformer_part_A.onnx",
                "transformer_part_B.onnx",
                "lm_head.onnx",
            }
            if not self._split_model:
                quantized_components.add("model.onnx")

            if (
                self._split_lm_head
                and self._weight_quantization is not None
                and model_path.name in quantized_components
            ):
                bits = 4 if self._weight_quantization == "int4" else 8

                self._logger.info(
                    "(ONNX-quantize) Quantizing %s weights to INT%d%s...",
                    model_path.name,
                    bits,
                    " (GPTQ)" if self._gptq_checkpoint else "",
                )

                quantizer = _QwenDQLOnlyQuantizer(
                    model_path=model_path,
                    output_path=quantized_model_path,
                    # One-hot rotary table lookups are not weight MatMuls.
                    skip_layers=[ReplaceLegacyRotaryCache.TABLE_NAME, PrecomputeRotaryTables.TABLE_NAME],
                )

                # Reuse the already shape-inferred model instead of loading
                # the original uninferred graph again.
                quantizer._model = fp32_model

                quant_config = QuantizationConfig.uniform(
                    bits=bits,
                    block_size=32,
                )

                matmul_info = quantizer._find_matmul_weights(
                    fp32_model
                )

                dql_kwargs = {}
                if self._gptq_checkpoint is not None:
                    dql_kwargs["precomputed"] = self._load_gptq_weights(
                        matmul_info, source_dir / "token_id_lut.npy"
                    )

                quantizer._quantize_to_dql(
                    fp32_model,
                    matmul_info,
                    quant_config,
                    **dql_kwargs,
                )

                self._logger.info(
                    "(ONNX-quantize) Quantized %d MatMul weight layers in %s",
                    len(matmul_info),
                    model_path.name,
                )

            self._save_large_external_model(fp32_model, quantized_model_path)
            self._export_paths[comp] = quantized_model_path
        self._copy_runtime_assets(self._quantize_dir, source_dir)

    def convert_models(
        self,
        convert_dir: str | os.PathLike | None = None,
        preserve_io: bool = False,
    ):
        """
        Convert Qwen fp32 -> bf16 and int64 -> int32 without using
        in-memory ONNX shape inference.

        Qwen3-0.6B uses multi-gigabyte external tensor data, which exceeds
        protobuf serialization limits in the shared converter's shape-
        inference path.
        """

        if not self._convert_dtypes:
            self._logger.warning(
                "Skipping conversion as convert_dtypes==False"
            )
            return

        self._convert_dir = Path(
            convert_dir or self._convert_dir
        )

        if self._convert_dir.exists():
            shutil.rmtree(
                self._convert_dir,
                ignore_errors=True,
            )

        self._convert_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        source_dir = self._export_paths["model"].parent

        for comp, model_path in self._export_paths.items():
            converted_model_path = (
                self._convert_dir / model_path.name
            )

            self._logger.info(
                "(ONNX-convert) Converting model '%s' to dtype bf16...",
                str(model_path),
            )

            # Populate intermediate tensor dtype metadata before BF16 conversion.
            # Qwen3-0.6B is too large for in-memory shape inference, so use
            # ONNX's path-based inference on a temporary FP32 model.
            inferred_fp32_path = (
                Path(model_path).with_name(
                    f"{Path(model_path).stem}_fp32_inferred.onnx"
                )
            )

            try:
                onnx.shape_inference.infer_shapes_path(
                    model_path,
                    inferred_fp32_path,
                    data_prop=True,
                )

                fp32_model = onnx.load(inferred_fp32_path)
            finally:
                if inferred_fp32_path.exists():
                    inferred_fp32_path.unlink()

            bf16_converter = _QwenFP32Converter(
                "bf16",
                convert_io=not preserve_io,
            )

            bf16_model = bf16_converter.convert_model(
                fp32_model
            )

            self._save_large_external_model(
                bf16_model,
                converted_model_path,
            )

            self._infer_converted_shapes(
                converted_model_path,
            )

            self._logger.info(
                "(ONNX-convert) Successfully converted model to dtype bf16 @ '%s'",
                str(converted_model_path),
            )

            self._logger.info(
                "(ONNX-convert) Converting model '%s' to dtype int32...",
                str(converted_model_path),
            )

            bf16_model = onnx.load(
                converted_model_path
            )

            int64_converter = _QwenInt64Converter(
                "int32",
                convert_io=not preserve_io,
                enforce_io_casts=True,
            )

            converted_model = int64_converter.convert_model(
                bf16_model
            )

            if self._split_lm_head:
                converted_editor = DecoderGraphEditor.from_onnx(
                    converted_model,
                    self._onnx_export_dtype,
                    **self._editor_dump_kwargs(converted_model_path),
                )

                if model_path.name != "lm_head.onnx":
                    converted_editor.apply_specs(
                        self.graph_edit_blocks()["transformer.convert"], self._harness,
                    )

                # Torq takes int32 shape parameters, which ONNX shape inference rejects.
                converted_model = converted_editor.to_onnx(
                    check_type=False,
                    strict_mode=False,
                    override_ir=converted_model.ir_version,
                )

            self._save_large_external_model(
                converted_model,
                converted_model_path,
            )

            self._infer_converted_shapes(
                converted_model_path,
            )

            self._logger.info(
                "(ONNX-convert) Successfully converted model to dtype int32 @ '%s'",
                str(converted_model_path),
            )

            self._export_paths[comp] = (
                converted_model_path
            )

        if self._split_lm_head:
            embeddings_src = source_dir / "token_embeddings.npy"
            embeddings_dst = self._convert_dir / "token_embeddings.npy"

            if not embeddings_src.exists():
                raise FileNotFoundError(
                    f"Qwen split runtime requires {embeddings_src}"
                )

            embeddings = np.load(
                embeddings_src,
                mmap_mode="r",
            )

            embeddings_bf16 = np.asarray(
                embeddings,
                dtype=ml_dtypes.bfloat16,
            )

            np.save(
                embeddings_dst,
                embeddings_bf16,
            )

            self._logger.info(
                "(ONNX-convert) Converted token embeddings to BF16 @ '%s'",
                str(embeddings_dst),
            )

            lut_src = source_dir / "token_id_lut.npy"
            lut_dst = self._convert_dir / "token_id_lut.npy"

            if not lut_src.exists():
                raise FileNotFoundError(
                    f"Qwen split runtime requires {lut_src}"
                )

            lut = np.load(lut_src)

            np.save(
                lut_dst,
                np.asarray(lut, dtype=np.int32),
            )

            self._logger.info(
                "(ONNX-convert) Converted token ID LUT to int32 @ '%s'",
                str(lut_dst),
            )

        self._copy_runtime_assets(
            self._convert_dir,
            self._export_dir,
            include_npy_data=False,
        )

    def export_torq(
        self,
        torq_export_dir: str | os.PathLike | None = None,
        torq_compile_args: list[str] | None = None,
        use_binary: bool = False,
        skip: list[str] | None = None,
        local_compile: bool = False,
        compiler_path: str | Path | None = None,
    ):
        """
        Compile the Qwen ONNX model directly from its external-data file.

        Each component is compiled with the flags that this package's
        ``compile_flags.json`` validates for the installed compiler version:
        ``common``, then the list under the component's own name
        (``transformer``, ``lm_head``), then ``torq_compile_args``. With
        ``--split-lm-head`` the transformer is written as ``transformer.vmfb``.

        The shared exporter reloads the full model into GraphSurgeon and
        re-saves it before compilation. Qwen3-0.6B uses multi-gigabyte
        external tensor data, so that preprocessing path is avoided here.

        The Qwen static/converted ONNX model has already been cleaned,
        shape-finalized, and validated before reaching this stage.
        """

        self._torq_dir = Path(
            torq_export_dir or self._torq_dir
        )

        skip = skip or []

        if self._split_model:
            skip = list(skip) + ["model"]

        flags_entry = self._compile_flags_entry(compiler_path)
        common_flags = list(flags_entry.get("common") or [])
        component_flags = {}
        for comp, path in self._export_paths.items():
            if comp not in skip:
                name = "transformer" if comp == "model" and self._split_lm_head else Path(path).stem
                flags = common_flags + list(flags_entry.get(name) or []) + list(torq_compile_args or [])
                component_flags[comp] = self._decoder_compile_flags(flags, comp, compiler_path, torq_compile_args or ())

        if self._torq_dir.exists():
            shutil.rmtree(self._torq_dir, ignore_errors=True)
        self._torq_dir.mkdir(parents=True, exist_ok=True)

        for comp, onnx_path in self._export_paths.items():
            if comp in skip:
                self._logger.info(
                    "(Torq-export) Skipping %s",
                    comp,
                )
                continue

            self._logger.info(
                "(Torq-export) Exporting %s model @ '%s' to Torq...",
                comp,
                str(onnx_path),
            )

            # Reading the protobuf metadata without loading external tensor
            # values is safe and gives us the model's existing opset.
            metadata_model = onnx.load(
                onnx_path,
                load_external_data=False,
            )

            opset = next(
                (
                    entry.version
                    for entry in metadata_model.opset_import
                    if entry.domain in ("", "ai.onnx")
                ),
                None,
            )

            name = "transformer" if comp == "model" and self._split_lm_head else Path(onnx_path).stem
            compile_torq_model(
                onnx_path,
                self._torq_dir,
                opset=opset,
                compiler_args=component_flags[comp],
                use_binary=use_binary,
                local_compile=local_compile,
                compiler_path=compiler_path,
            )

            if name != Path(onnx_path).stem:
                for suffix in (".vmfb", ".mlir"):
                    os.replace(
                        self._torq_dir / f"{Path(onnx_path).stem}{suffix}",
                        self._torq_dir / f"{name}{suffix}",
                    )

            self._logger.info(
                "(Torq-export) Successfully exported '%s/%s.vmfb'",
                str(self._torq_dir),
                name,
            )

        self._copy_runtime_assets(
            self._torq_dir,
            self._export_paths["model"].parent,
        )
        self._name_trimmed_lm_head()


def _resolve_gptq_checkpoint(args: argparse.Namespace) -> Path | None:
    """Return the GPTQ checkpoint directory to take INT4 weights from, or None.

    A local --gptq-checkpoint wins. Otherwise the GPTQ weights of --model-size
    are downloaded from its Synaptics Hugging Face repository. These weights
    are only correct for the default source of --model-size: with another
    --hf-repo or an --onnx-source-dir the export uses round-to-nearest.
    """
    if args.weight_quantization != "int4" or not args.gptq:
        return None
    if args.gptq_checkpoint:
        return Path(args.gptq_checkpoint)
    spec = QWEN_MODELS[args.model_size].get("gptq")
    if not spec:
        return None
    default_repo = QWEN_MODELS[args.model_size]["hf_repo"]
    if (args.hf_repo and args.hf_repo != default_repo) or args.onnx_source_dir:
        # The hosted GPTQ weights have the same shapes as any model of this
        # size, so a wrong source would not fail. It would silently replace
        # the weights of a fine-tuned model with the base model weights.
        logging.getLogger(__name__).warning(
            "The hosted GPTQ weights are for '%s', but the source is another "
            "model. Using round-to-nearest INT4. For GPTQ, run "
            "int4quant/run_gptq.py --model-id <repo> and pass --gptq-checkpoint.",
            default_repo,
        )
        return None
    repo_id, subdir = spec.rsplit("/", 1)
    local = snapshot_download(repo_id, allow_patterns=[f"{subdir}/*"])
    return Path(local) / subdir


def export_qwen_from_args(args: argparse.Namespace) -> None:
    configure_logging(args.logging)

    hf_repo = args.hf_repo or QWEN_MODELS[args.model_size]["hf_repo"]
    weight_quantization = (
        None if args.weight_quantization == "none" else args.weight_quantization
    )
    if weight_quantization and not args.split_lm_head and not args.split_model:
        weight_quantization = None
    # Quantized exports are compiled from the converted (bf16/int32) stage.
    convert_dtypes = args.convert_dtypes or weight_quantization is not None

    exporter = QwenModelExporter(
        static_models=not args.dynamic_models,
        hf_repo=hf_repo,
        hf_repo_subdir=args.hf_repo_subdir,
        max_gen_tokens=args.max_gen_tokens,
        models_dir=args.models_dir,
        onnx_source_dir=args.onnx_source_dir,
        show_model_info=args.show_model_info,
        convert_dtypes=convert_dtypes,
        split_model=args.split_model,
        split_lm_head=args.split_lm_head,
        weight_quantization=weight_quantization,
        gptq_checkpoint=None if args.view_graph_edits else _resolve_gptq_checkpoint(args),
    )
    from ...model_export.prefill import configure_batch_prefill
    configure_batch_prefill(exporter, args)
    exporter.set_graph_edit_harness(GraphEditHarness.from_args(args))
    if args.view_graph_edits:
        print(render_graph_edit_plan(exporter.describe_graph_edits()))
        return

    # The generic ONNX cleanup serializes the whole model in memory. The Qwen
    # models have more than 2 GB of fp32 weights, so the cleanup cannot run.
    exporter.export_onnx(
        validate=not args.skip_validation,
        cleanup=False,
    )

    if weight_quantization is not None:
        exporter.weight_quantize_models()

    if convert_dtypes:
        exporter.convert_models(
            preserve_io=args.preserve_io_dtypes,
        )

    if not args.skip_torq:
        exporter.export_torq(
            torq_compile_args=args.compile_flags or [],
            use_binary=args.use_binary,
            local_compile=args.local_compile,
            compiler_path=args.compiler_path,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Qwen to ONNX and Torq"
    )

    add_qwen_export_args(parser)
    export_qwen_from_args(parser.parse_args())


if __name__ == "__main__":
    main()
