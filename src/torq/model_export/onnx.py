# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import inspect
import json
import logging
import os
import re
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import google.protobuf.message
import ml_dtypes
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnxruntime.transformers.optimizer import optimize_model
from torq.lab.quantization.onnx.weights import WeightQuantizer
from torq.lab.quantization.onnx.dynamic import (
    analyze_dynamic_quantization,
    onnx_dynamic_quantize_file,
    summarize_dynamic_quantization,
)

from ..utils.compile import (
    export_torq,
    COMPILE_FLAGS_FILE,
    get_iree_version,
    read_compile_flags_file,
    select_compile_flags_entry,
)
from ..utils.onnx import (
    get_model_opset,
    get_model_ops_count,
    print_onnx_model_inputs_outputs_info,
    check_dynamic_shapes,
    external_data_cwd,
    load_onnx_lazy,
    save_onnx,
)
from .cleanup import cleanup_onnx_model
from ..graph_edit.harness import EditSpec, GraphEditHarness

__all__ = [
    "FP_EXPORT_DTYPE_MAPPING",
    "ORTOptimizerConfig",
    "OnnxModelExporterBase",
]

# 384 MiB of NSS program space: a 16-layer batched prefill (64 tokens) emits
# ~10.2 MB of programs vs the compiler's 8 MB default, and a 26-layer prefill
# (gemma3-1b) or the VL vision / image-decoder builds (~195-205 MB) need more
# still. Harmless for components that fit.
TORQ_MAX_NSS_PROGRAMS_SIZE = "402653184"

FP_EXPORT_DTYPE_MAPPING: Final[dict] = {
    "float": onnx.TensorProto.FLOAT,
    "fp32" : onnx.TensorProto.FLOAT,
    "fp16" : onnx.TensorProto.FLOAT16
}


@dataclass
class ORTOptimizerConfig:
    num_heads: int
    hidden_size: int
    model_type: str = "bert"
    verbose: bool = False
    extra_args: dict[str, Any] = field(default_factory=dict)


class DQLWeightQuantizer(WeightQuantizer):
    """Emit valid fp32 ONNX with both current and older compiler wheels."""

    def _convert_non_weight_to_bf16(self, model) -> None:
        # Older wheels invoke this hook after emitting DequantizeLinear nodes.
        pass

    def _quantize_to_dql(self, model, matmul_info, config, precomputed=None) -> None:
        node_count = len(model.graph.node)
        super()._quantize_to_dql(model, matmul_info, config, precomputed=precomputed)
        # Older wheels also emit bf16 scales. DQL returns the scale dtype,
        # so the newly generated scales must match the fp32 activations.
        added_nodes = len(model.graph.node) - node_count
        scales = {node.input[1] for node in model.graph.node[:added_nodes]}
        for init in model.graph.initializer:
            if init.name in scales and init.data_type == onnx.TensorProto.BFLOAT16:
                values = onnx.numpy_helper.to_array(init).astype(np.float32)
                init.CopyFrom(onnx.numpy_helper.from_array(values, name=init.name))


class OnnxModelExporterBase(ABC):

    def __init__(
        self,
        model_dtype: str,
        static_models: bool,
        config: Mapping[str, Any],
        models_dir: str | os.PathLike,
        *,
        show_model_info: bool = False,
        dynamic_quantize: bool = False,
        opt_configs: Mapping[str, ORTOptimizerConfig] | None = None,
        skip_export: list[str] | None = None,
        split_weights: bool = False,
        decoder_component: str | None = None,
        prefill_profile_repo: str | None = None,
        batch_prefill: bool = False,
        batch_prefill_sizes: tuple[int, ...] | None = None,
    ):
        self._logger = logging.getLogger(self.__class__.__name__)

        self._harness: GraphEditHarness | None = None
        self._model_dtype = model_dtype
        self._config = config
        self._models_dir = Path(models_dir)
        self._static_models = static_models
        self._show_model_info = show_model_info
        self._dynamic_quantize = dynamic_quantize
        self._opt_configs = opt_configs
        if model_dtype == "bf16":
            raise ValueError("Use FP32 source ONNX and --torq-convert-dtypes at compile time for BF16")
        self._onnx_export_dtype = FP_EXPORT_DTYPE_MAPPING.get(model_dtype, onnx.TensorProto.FLOAT)
        self._skip_export = set(skip_export or [])
        # --split-weights: export component files with tensor data above 1024
        # bytes in an external <model>.onnx.data file (see save_onnx); also
        # the storage form for --dump-after-edit
        # files.
        self._split_weights = split_weights
        # Directory setup (which downloads or optimum-exports the source model)
        # and loading that source ONNX are deferred to _prepare(), so read-only
        # commands like --view-graph-edits can build an exporter without hitting
        # the network or reading a large model.
        self._onnx_dir: Path | None = None
        self._export_dir: Path | None = None
        self._quantize_dir: Path | None = None
        self._torq_dir: Path | None = None
        self._decoder_component = decoder_component
        self._prefill_profile_repo = prefill_profile_repo
        self._component_precision: dict[str, str] = {}
        self._export_paths: dict[str, Path] = {}
        self._components: dict[str, onnx.ModelProto] = {}
        self._prepared = False
        from .prefill import set_batch_prefill
        set_batch_prefill(self, batch_prefill, batch_prefill_sizes)

    @property
    def _prefill_chunk_len(self):
        return None if self._symbolic_prefill else 1

    def _prepare(self) -> None:
        """Resolve the export directories and load the source ONNX.

        Idempotent, and called by every entry point that needs either. Kept out
        of ``__init__`` because it is the expensive, network-touching part of
        setting up an exporter.
        """
        if self._prepared:
            return
        self._onnx_dir, self._export_dir, self._quantize_dir, self._torq_dir = self._setup_dirs()
        components = self._load_onnx()
        for name, model in components.items():
            graph = model.graph
            if any(init.data_type == onnx.TensorProto.BFLOAT16 for init in graph.initializer) or any(
                value.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16
                for value in (*graph.input, *graph.output, *graph.value_info)
            ):
                raise ValueError(f"Component {name!r} uses BF16 ONNX. Export the original FP32 model.")
        self._components = components
        self._prepared = True

    def _copy_runtime_assets(
        self,
        dst_dir: str | os.PathLike,
        src_dir: str | os.PathLike | None = None,
        *,
        include_npy_data: bool = True,
    ) -> None:
        src_dir = Path(src_dir or self._export_paths["model"].parent)
        dst_dir = Path(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        patterns = ["*.json", "*.jinja", "*.model", "*.tiktoken", "*.txt", "*.spm", "*.vocab"]
        if include_npy_data:
            patterns.append("*.npy")
        for pattern in patterns:
            for src_path in src_dir.glob(pattern):
                # Compiler flags describe this stage, not the source stage.
                if src_path.is_file() and src_path.name != "compile_flags.json":
                    dst_path = dst_dir / src_path.name
                    if src_path.resolve() != dst_path.resolve():
                        shutil.copy2(src_path, dst_path)

    # Dtypes --torq-convert-io-dtype converts the vmfb I/O to.
    _RUNTIME_DTYPE_MAP: Final[dict[str, type]] = {
        "float32": ml_dtypes.bfloat16,
        "int64": np.int32,
    }

    def _stage_runtime_dtype_artefacts(self, variant_roots: set[Path]) -> None:
        """Copy each variant's ``.npy`` artefacts into ``self._torq_dir`` in
        the runtime dtype the compiled vmfbs expect, along with runtime metadata,
        so that the compiled dir is complete for the runners.
        """
        for root in sorted(variant_roots):
            self._copy_runtime_assets(self._torq_dir, root, include_npy_data=False)
            for npy in sorted(root.glob("*.npy")):
                data = np.load(npy)
                dst = self._torq_dir / npy.name
                if (dtype := self._RUNTIME_DTYPE_MAP.get(data.dtype.name)) is not None:
                    data = data.astype(dtype, copy=False)
                    np.save(dst, data)
                else:
                    shutil.copy2(npy, dst)
                self._logger.info(
                    "(Torq-export) Staged '%s' (%s) -> '%s'", npy.name, data.dtype, dst
                )

    @staticmethod
    def _compiler_flag_enabled(compiler_args: list[str], flag: str) -> bool:
        """Read a boolean torq-compile flag (off by default); the last occurrence wins."""
        for option in reversed(compiler_args):
            name, _, value = option.partition("=")
            if name.startswith("-") and name.lstrip("-") == flag:
                return value.lower() in ("", "true", "1")
        return False

    def _stage_compiled_assets(self, roots: set[Path], compiler_args: list[str]) -> None:
        # --torq-convert-io-dtype acts only inside the --torq-convert-dtypes pass.
        if all(
            self._compiler_flag_enabled(compiler_args, flag)
            for flag in ("torq-convert-dtypes", "torq-convert-io-dtype")
        ):
            self._stage_runtime_dtype_artefacts(roots)
            return
        for root in sorted(roots):
            self._copy_runtime_assets(self._torq_dir, root)

    def _name_trimmed_lm_head(self, *src_dirs: str | os.PathLike) -> None:
        """Rename ``lm_head.vmfb`` in ``self._torq_dir`` to ``lm_head.vmfb.trim``
        when the vocabulary is trimmed (a ``token_id_lut.npy`` in the torq dir or
        in one of ``src_dirs``), the name the Synaptics model repos use for a
        trimmed-vocabulary LM head.
        """
        lm_head = Path(self._torq_dir) / "lm_head.vmfb"
        dirs = [Path(self._torq_dir), *(Path(d) for d in src_dirs)]
        if not lm_head.exists() or not any((d / "token_id_lut.npy").exists() for d in dirs):
            return
        trimmed = lm_head.with_name("lm_head.vmfb.trim")
        os.replace(lm_head, trimmed)
        self._logger.info("(Torq-export) Trimmed-vocabulary LM head: '%s'", trimmed)

    def _compile_flags_file(self) -> Path:
        """Location of this model's validated torq-compile flag set: the
        ``compile_flags.json`` shipped in the exporter's package, next to the
        exporter class's source file.
        """
        return Path(inspect.getfile(self.__class__)).parent / COMPILE_FLAGS_FILE

    def _compile_flags_entry(self, compiler_path=None):
        data = read_compile_flags_file(self._compile_flags_file())
        version = get_iree_version(compiler_path)
        if self._symbolic_prefill and version and "dev" in version and version not in data and data:
            # Supported branch wheels carry a 0.dev0 timestamp, not a release
            # version. Keep the model's current flags on this feature path.
            baseline = max(data, key=lambda value: tuple(map(int, re.findall(r"\d+", value))))
            self._logger.warning("Using %s model flags with development compiler %s", baseline, version)
            return {key: value for key, value in data[baseline].items() if key != "batch_prefill"}
        return select_compile_flags_entry(data, version)

    def _model_compile_flags(
        self,
        *,
        quantized: bool = False,
        compiler_path: str | os.PathLike | None = None,
        component: str | None = None,
    ) -> list[str]:
        """The validated torq-compile flag set for this model, if the exporter's
        package ships a ``compile_flags.json``"""
        entry = self._compile_flags_entry(compiler_path)
        groups = ["common", "dynamic_quantize"] if quantized else ["common"]
        if component:
            groups.append(component)
        return [flag for group in groups for flag in entry.get(group) or []]

    def _auto_torq_compile_extras(self) -> list[str]:
        """torq-compile flags derived from this run's export options."""
        return []

    def _write_compile_flags_snapshot(self, variant_dir: str | os.PathLike, *, quantized: bool = False) -> None:
        """Record the auto-applied torq-compile flags in the variant dir. """
        flags = self._model_compile_flags(quantized=quantized) + self._auto_torq_compile_extras()
        if not flags:
            return
        path = Path(variant_dir) / COMPILE_FLAGS_FILE
        path.write_text(json.dumps({"flags": flags}, indent=2) + "\n")
        self._logger.info("(Torq-export) Recorded compile flags in '%s'", path)

    @property
    def export_dir(self) -> Path:
        self._prepare()
        return self._export_dir

    def set_graph_edit_harness(self, harness: GraphEditHarness | None) -> None:
        """Attach a parsed graph-edit harness used by ``make_static`` / view."""
        self._harness = harness

    def graph_edit_blocks(self) -> dict[str, list[EditSpec]]:
        """Return the exporter's default graph-edit blocks (name -> ordered specs).

        Each block corresponds to a contiguous run of graph edits applied to a
        component/graph.  Override in subclasses that use the declarative
        harness; used both by ``make_static`` (as the default specs fed to
        ``OnnxGraphEditor.apply_specs``) and by ``--view-graph-edits``.
        """
        return {}

    def describe_graph_edits(self) -> dict[str, list[EditSpec]]:
        """Return the finalized (harness-merged) edit blocks for display."""
        harness = self._harness or GraphEditHarness()
        return {
            name: harness.finalize(specs)
            for name, specs in self.graph_edit_blocks().items()
        }

    @abstractmethod
    def _setup_dirs(self) -> list[Path]:
        """Return ``(onnx_dir, export_dir, quantize_dir, torq_dir)``.

        ``export_dir`` and ``quantize_dir`` are the base and quantized
        variants. Each is self-contained
        (ONNX components + runtime assets) so it can be deployed as-is.

        ``torq_dir`` is the ``compiled/`` subdirectory of the variant that is
        actually compiled. The
        vmfbs + MLIR live right next to their source ONNX, and since every
        pipeline step wipes its own destination dir up front, regenerating a
        variant's ONNX always removes its stale compiled artifacts.
        """
        ...

    @abstractmethod
    def _load_onnx(self) -> dict[str, onnx.ModelProto]: ...

    def check_model(self, model: onnx.ModelProto, skip_data_prop: bool = False) -> onnx.ModelProto:
        if model.ir_version > 10:
            self._logger.warning(
                "Warning: Model IR version is > 10 (%d), which might be unsupported by onnxruntime",
                model.ir_version
            )
        model = onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True, data_prop=not skip_data_prop
        )
        with external_data_cwd(model):
            onnx.checker.check_model(model, full_check=True)
        return model

    def optimize_model(self, model_path: str | os.PathLike, opt_config: ORTOptimizerConfig):
        optimized = optimize_model(
            str(model_path),
            model_type=opt_config.model_type,
            num_heads=opt_config.num_heads,
            hidden_size=opt_config.hidden_size,
            only_onnxruntime=True,
            verbose=opt_config.verbose,
            **opt_config.extra_args
        )
        # ORT holds the whole model in memory here; free it before going lazy.
        optimized.save_model_to_file(str(model_path), use_external_data_format=True)
        del optimized
        optimized_model = onnx.shape_inference.infer_shapes(
            load_onnx_lazy(model_path), check_type=True, strict_mode=True, data_prop=False
        )
        self._save_component_model(optimized_model, model_path)

    @abstractmethod
    def make_static(self): ...

    @abstractmethod
    def apply_post_static_patches(self, model_path: str | os.PathLike, component: str): ...

    @abstractmethod
    def validate_onnx(self, n_iters: int = 5): ...

    def _allows_dynamic_shapes(self, component: str) -> bool:
        """Whether ``component`` is *intentionally* exported with dynamic shapes.

        A static export normally hard-fails on any leftover dynamic dim, but a
        multi-component model can legitimately ship a dynamic component that is
        never chip-compiled (e.g. an ORT/host-side subgraph). Override to exempt
        those from the static-shape verification.
        """
        return False

    def _export_path_for_component(self, component: str) -> Path:
        return self._export_dir / f"{component}.onnx"

    def _save_component_model(self, model: onnx.ModelProto, path: str | os.PathLike) -> None:
        """Save an in-progress component with its weights split out, so the
        next stage can load it lazily (``load_onnx_lazy``) instead of
        materializing every weight; ``export_onnx`` settles the final layout.
        """
        save_onnx(model, path, split=True)

    def _editor_dump_kwargs(self, final_path: Path) -> dict:
        """Editor kwargs enabling per-edit graph dumps next to the final model file.

        The dump trigger comes from the attached graph-edit harness
        (``--dump-after-edit``). Dumps land in ``<export-dir>/intermediates``
        so the final export (and later pipeline steps) never clobbers them.
        """
        harness = self._harness
        if harness is None or harness.dump_after_edit is None:
            return {}
        return {
            "dump_path": final_path.parent / "intermediates" / final_path.name,
            "dump_after_edit": harness.dump_after_edit,
        }

    def _copy_external_data(self, src: str | os.PathLike, dst: Path) -> None:
        """Copy the ``<src>.data`` file next to ``dst`` when present."""
        data_src = Path(src).with_name(Path(src).name + ".data")
        if data_src.exists():
            shutil.copy2(data_src, dst.parent / data_src.name)

    @staticmethod
    def sanitize_onnx_names(model: onnx.ModelProto) -> onnx.ModelProto:
        """Replace characters illegal in MLIR identifiers in all tensor names."""
        _illegal = re.compile(r'[^a-zA-Z0-9_./]+')

        def _clean(name: str) -> str:
            return _illegal.sub('_', name).strip('_')

        rename_map: dict[str, str] = {}
        for init in model.graph.initializer:
            clean = _clean(init.name)
            if clean != init.name:
                rename_map[init.name] = clean
        for node in model.graph.node:
            for out in node.output:
                clean = _clean(out)
                if clean != out:
                    rename_map[out] = clean
        if not rename_map:
            return model
        for init in model.graph.initializer:
            if init.name in rename_map:
                init.name = rename_map[init.name]
        for node in model.graph.node:
            for i, inp in enumerate(node.input):
                if inp in rename_map:
                    node.input[i] = rename_map[inp]
            for i, out in enumerate(node.output):
                if out in rename_map:
                    node.output[i] = rename_map[out]
        for io in list(model.graph.input) + list(model.graph.output):
            if io.name in rename_map:
                io.name = rename_map[io.name]
        for vi in model.graph.value_info:
            if vi.name in rename_map:
                vi.name = rename_map[vi.name]
        return model

    def export_onnx(self, validate: bool = True, cleanup: bool = True):
        self._prepare()
        # Reset the export dir here rather than in __init__ so that constructing
        # an exporter (e.g. to render --view-graph-edits) never destroys a
        # previous export's artifacts.
        if self._export_dir.exists():
            if self._torq_dir == self._export_dir / "compiled":
                # This run compiles the base variant: wipe the whole dir so the
                # regenerated ONNX drops its stale compiled/ artifacts.
                shutil.rmtree(self._export_dir, ignore_errors=True)
            else:
                # A quantized run only regenerates the base-dtype ONNX as its
                # input and compiles elsewhere: keep the base variant's own
                # compiled/ from an earlier plain run, wipe everything else.
                for child in self._export_dir.iterdir():
                    if child.name == "compiled":
                        continue
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink()
        self._export_dir.mkdir(parents=True, exist_ok=True)
        self._component_precision.clear()
        self._copy_runtime_assets(self._export_dir, self._onnx_dir)
        self._write_compile_flags_snapshot(self._export_dir)

        if self._static_models:
            self.make_static()

        for comp, model in self._components.items():
            if comp in self._skip_export:
                self._logger.info("Skipping export of component %s", comp)
                continue
            self._export_paths[comp] = self._export_path_for_component(comp)
            model = self.sanitize_onnx_names(model)
            if cleanup:
                # Idempotent and cheap (~1 s no-op re-run on a 250-node
                # graph), so safe to run even on already-clean exports. The
                # cleanup is an optimization: a failure must not break an
                # export that works without it.
                self._logger.info("(%s) Cleaning up exporter artifacts...", comp)
                try:
                    model = cleanup_onnx_model(model)
                except Exception:
                    self._logger.warning(
                        "(%s) ONNX cleanup failed; continuing with the "
                        "uncleaned model", comp, exc_info=True,
                    )
            self._logger.info("(%s) Checking model...", comp)
            model = self.check_model(model)
            self._save_component_model(model, self._export_paths[comp])
            self._logger.info("(%s) Optimizing model...", comp)
            symbolic_decoder = self._symbolic_prefill and comp == self._decoder_component
            if (opt_config := self._opt_configs.get(comp)) and not symbolic_decoder:
                self.optimize_model(self._export_paths[comp], opt_config)
            if self._static_models:
                self._logger.info("(%s) Applying post-static conversion patches...", comp)
                self.apply_post_static_patches(self._export_paths[comp], comp)
            self.check_model(load_onnx_lazy(self._export_paths[comp]))
            if self._static_models and self._allows_dynamic_shapes(comp):
                self._logger.info(
                    "(%s) Skipping static-shape verification (component is "
                    "exported dynamic by design)", comp
                )
            elif symbolic_decoder:
                from .prefill import validate_symbolic_decoder
                validate_symbolic_decoder(load_onnx_lazy(self._export_paths[comp]))
            elif self._static_models:
                self._logger.info("(%s) Verifying static shapes...", comp)
                dynamic_shapes = check_dynamic_shapes(load_onnx_lazy(self._export_paths[comp]))
                if dynamic_shapes:
                    raise ValueError(
                        f"Model '{comp}' still has dynamic shapes: {json.dumps(dynamic_shapes)}"
                    )
            if self._show_model_info:
                print(f"\n\nInfo for model '{self._export_paths[comp]}':")
                print_onnx_model_inputs_outputs_info(self._export_paths[comp])
                print(f"\nModel ops summary:")
                print(
                    json.dumps(
                        get_model_ops_count(load_onnx_lazy(self._export_paths[comp])), indent=4
                    ),
                    end="\n\n",
                )
            self._logger.info("(%s) Saved model to '%s'", comp, str(self._export_paths[comp]))

        if not self._split_weights:
            # Single-file layout for every component that fits the 2 GiB limit.
            for path in self._export_paths.values():
                save_onnx(load_onnx_lazy(path), path)

        if validate:
            if self._skip_export:
                self._logger.warning("Skipping validation as components %s have not been exported", str(self._skip_export))
            else:
                self.validate_onnx()

    def dynamic_quantize_models(
        self,
        quantize_dir: str | os.PathLike | None = None,
        skip: list[str] | None = None,
        analyze_nodes: bool = False,
        **quantize_kwargs,
    ):
        if not self._dynamic_quantize:
            self._logger.warning("Skipping dynamic quantization as dynamic_quantize==False")
            return
        self._prepare()
        self._quantize_dir = Path(quantize_dir or self._quantize_dir)
        skip = skip or []
        if self._quantize_dir.exists():
            shutil.rmtree(self._quantize_dir, ignore_errors=True)
        self._quantize_dir.mkdir(parents=True, exist_ok=True)
        for comp, model_path in self._export_paths.items():
            if comp in skip:
                self._export_paths[comp] = Path(shutil.copy2(model_path, self._quantize_dir))
                self._copy_external_data(model_path, self._export_paths[comp])
                continue
            self._logger.info("(ONNX-quantize) Dynamically quantizing model '%s' to 8-bit integer...", str(model_path))
            quantized_model_path = self._quantize_dir / model_path.name
            try:
                onnx_dynamic_quantize_file(
                    model_path, quantized_model_path,
                    **quantize_kwargs
                )
            except google.protobuf.message.EncodeError:
                # >2 GiB model: ORT's in-memory quant_pre_process can't
                # serialize it. Run the large-model quantize path instead.
                self._logger.info(
                    "(ONNX-quantize) '%s' exceeds the 2 GiB protobuf limit; "
                    "quantizing with the large-model path", model_path.name,
                )
                self._quantize_large_model(
                    model_path, quantized_model_path, **quantize_kwargs
                )
            self._logger.info("(ONNX-quantize) Successfully dynamically quantizied model @ '%s'", str(quantized_model_path))
            summary = summarize_dynamic_quantization(model_path, quantized_model_path)
            self._logger.info(
                "(ONNX-quantize) Quantization summary for '%s': kl=%.6g cosine=%.6f max_abs_error=%.6g [%s]",
                comp, summary["kl"], summary["cosine"], summary["max_abs_error"], summary["classification"],
            )
            if analyze_nodes:
                self._logger.info("(ONNX-quantize) Analyzing per-node quantization sensitivity for '%s'...", str(model_path))
                report = analyze_dynamic_quantization(
                    model_path,
                    uint8_weights=quantize_kwargs.get("uint8_weights", False),
                    per_tensor=quantize_kwargs.get("per_tensor", False),
                )
                report_path = self._quantize_dir / f"{model_path.stem}_sensitivity.json"
                report_path.write_text(json.dumps(report, indent=2))
                self._logger.info(
                    "(ONNX-quantize) Saved sensitivity report (%d nodes) to '%s'", len(report), str(report_path)
                )
            self._export_paths[comp] = quantized_model_path
            self._component_precision[comp] = "w8a8"
            self._logger.debug("(ONNX-quantize) Update %s model path to '%s'", comp, str(quantized_model_path))
        self._copy_runtime_assets(self._quantize_dir, self._export_dir)
        self._write_compile_flags_snapshot(self._quantize_dir, quantized="w8a8" in self._component_precision.values())
        # Standalone compilation must also exclude INT8 flags for unchanged copies.
        self._record_component_compile_flags({
            comp: self._model_compile_flags(component=path.stem) + self._auto_torq_compile_extras()
            for comp, path in self._export_paths.items() if comp in skip
        })

    def _quantize_large_model(
        self,
        model_path: str | os.PathLike,
        quantized_model_path: Path,
        **quantize_kwargs,
    ) -> None:
        """Dynamic-quantize a >2 GiB model that ORT's ``quant_pre_process``
        can't serialize in memory.

        Preprocess with the large-model flags then quantize with
        ``use_external_data_format`` so no single-file save exceeds the limit.
        """
        from onnxruntime.quantization.preprocess import quant_pre_process

        preprocessed_path = quantized_model_path.with_name(
            f"{quantized_model_path.stem}_preprocess.onnx"
        )
        try:
            quant_pre_process(
                model_path,
                preprocessed_path,
                skip_symbolic_shape=True,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                external_data_location=f"{preprocessed_path.name}.data",
            )
            quantize_kwargs.setdefault("use_external_data_format", True)
            onnx_dynamic_quantize_file(
                preprocessed_path,
                quantized_model_path,
                skip_preprocess=True,
                **quantize_kwargs,
            )
        finally:
            preprocessed_path.unlink(missing_ok=True)
            preprocessed_path.with_name(preprocessed_path.name + ".data").unlink(missing_ok=True)
        # The quantizer's final single-file re-save of the (int8, sub-2 GiB)
        # result orphans the intermediate external data.
        quantized_model_path.with_name(quantized_model_path.name + ".data").unlink(missing_ok=True)

    def _decoder_compile_flags(self, flags, component, compiler_path=None, user_flags=()):
        from .prefill import decoder_compile_flags

        profile = {}
        if self._symbolic_prefill and self._prefill_profile_repo:
            entry = self._compile_flags_entry(compiler_path)
            profiles = entry.get("batch_prefill", {}).get(self._prefill_profile_repo, {})
            precision = self._component_precision.get(self._decoder_component, self._model_dtype)
            profile = profiles.get(precision, {}).get(str(self._context_length), {})
        return decoder_compile_flags(self, flags, component, compiler_path, user_flags, profile=profile)

    def _record_component_compile_flags(self, component_flags: dict[str, list[str]]) -> None:
        """Save the effective flags next to each ONNX file for standalone compilation."""
        by_dir = {}
        for component, flags in component_flags.items():
            path = Path(self._export_paths[component])
            by_dir.setdefault(path.parent, {})[path.stem] = flags
        for root, components in by_dir.items():
            path = root / COMPILE_FLAGS_FILE
            data = read_compile_flags_file(path)
            data.setdefault("components", {}).update(components)
            path.write_text(json.dumps(data, indent=2) + "\n")

    def export_torq(
        self,
        torq_export_dir: str | os.PathLike | None = None,
        torq_compile_args: list[str] | None = None,
        use_binary: bool = False,
        skip: list[str] | None = None,
        local_compile: bool = False,
        compiler_path: str | Path | None = None,
    ):
        self._prepare()
        self._torq_dir = Path(torq_export_dir or self._torq_dir)
        skip = skip or []
        # Model/component flags, run-derived flags, then user overrides.
        user_args = list(torq_compile_args or [])
        extras = [] if any(arg.split("=", 1)[0] == "--torq-max-nss-programs-size" for arg in user_args) else self._auto_torq_compile_extras()
        component_flags = {
            comp: self._decoder_compile_flags(
                self._model_compile_flags(
                    quantized=self._component_precision.get(comp) == "w8a8",
                    compiler_path=compiler_path, component=Path(path).stem,
                )
                + extras + user_args, comp, compiler_path, user_args)
            for comp, path in self._export_paths.items() if comp not in skip
        }
        if self._torq_dir.exists():
            shutil.rmtree(self._torq_dir, ignore_errors=True)
        self._torq_dir.mkdir(parents=True, exist_ok=True)
        for comp, onnx_path in self._export_paths.items():
            if comp in skip:
                self._logger.info("(Torq-export) Skipping %s", comp)
                continue
            self._logger.info("(Torq-export) Exporting %s @ '%s' to Torq...", comp, str(onnx_path))
            model = load_onnx_lazy(onnx_path)
            graph = gs.import_onnx(model)
            graph.name = "main"
            graph.cleanup(
                remove_unused_graph_inputs=True, remove_unused_node_outputs=True
            ).toposort()
            model = gs.export_onnx(graph)
            model = self.check_model(model)
            save_onnx(model, onnx_path, split=self._split_weights)
            export_torq(
                onnx_path,
                self._torq_dir,
                opset=get_model_opset(model),
                compiler_args=component_flags[comp],
                use_binary=use_binary,
                local_compile=local_compile,
                compiler_path=compiler_path,
            )
            self._logger.info("(Torq-export) Successfully exported '%s/%s.vmfb'", str(self._torq_dir), onnx_path.stem)
        roots = {
            Path(onnx_path).parent
            for comp, onnx_path in self._export_paths.items()
            if comp not in skip
        }
        asset_flags = component_flags.get(self._decoder_component)
        if asset_flags is None:
            asset_flags = self._model_compile_flags(compiler_path=compiler_path) + extras + user_args
        self._stage_compiled_assets(roots, asset_flags)
        self._name_trimmed_lm_head(
            *{Path(p).parent for c, p in self._export_paths.items() if c not in skip}
        )
        self._record_component_compile_flags(component_flags)
