# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from huggingface_hub import hf_hub_download

from . import DEFAULT_HF_REPO, DEFAULT_SIZE, DEFAULT_VARIANT, PATCH_SIZE, VARIANTS, add_depth_anything_export_args
from ...graph_edit.harness import EditSpec, GraphEditHarness, render_graph_edit_plan
from ...graph_edit.onnx import OnnxGraphEditor, rewire_consumers
from ...model_export.hf import hf_download_source_model
from ...model_export.onnx import OnnxModelExporterBase
from ...utils.logging import configure_logging
from ...utils.onnx import load_onnx_lazy, validate_onnx_source_dir
from ...utils.ort import make_cpu_session

SOURCE_MODEL = "model_int8.onnx"
INPUT_NAME = "pixel_values"

# Above this size the graph tiles into so many NSS programs (about 143,000 at 518x518) that the stream-schedule
# prefetch pass takes over an hour and then leaves a Pad border fill without an NSS lowering.
STREAM_SCHEDULE_MAX_SIZE = 280
# Default NSS program area is 8 MiB; 518x518 needs 24.3 MiB.
LARGE_NSS_PROGRAMS_SIZE = str(32 * 1024 * 1024)


class DepthAnythingModelExporter(OnnxModelExporterBase):
    """Depth Anything V2 (dynamically quantized ``model_int8.onnx``) -> static, NSS-only Torq model.

    The source model quantizes activations at run time (``DynamicQuantizeLinear``) in front of int8
    ``MatMulInteger`` / ``ConvInteger`` weights; the float glue (LayerNorm, GELU, Softmax, residual adds) stays in
    float and runs as bf16 on the NPU.
    """

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        variant: Literal["fastest", "fast", "exact"] = DEFAULT_VARIANT,
        *,
        hf_repo: str = DEFAULT_HF_REPO,
        models_dir: str | os.PathLike = "models",
        onnx_source_dir: str | os.PathLike | None = None,
        show_model_info: bool = False,
        split_weights: bool = False,
    ):
        if size <= 0 or size % PATCH_SIZE:
            raise ValueError(f"Input size {size} is not a positive multiple of the {PATCH_SIZE}-pixel patch size")
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}', expected one of {VARIANTS}")
        self._size = size
        self._variant = variant
        self._hf_repo = hf_repo
        self._onnx_source_dir = validate_onnx_source_dir(onnx_source_dir)
        super().__init__(
            "fp32",
            True,
            {},
            Path(models_dir) / hf_repo,
            show_model_info=show_model_info,
            split_weights=split_weights,
            opt_configs={},
        )

    def _setup_dirs(self) -> list[Path]:
        if self._onnx_source_dir is not None:
            onnx_dir = self._onnx_source_dir
        else:
            onnx_dir = self._models_dir / "source"
            hf_download_source_model(self._hf_repo, SOURCE_MODEL, onnx_dir, subfolder="onnx")
            for name in ("config.json", "preprocessor_config.json"):
                hf_hub_download(self._hf_repo, name, local_dir=onnx_dir)
        variant = f"static_{self._size}" + ("" if self._variant == "exact" else f"_{self._variant}")
        export_dir = self._models_dir / "export" / "int8" / variant
        # The source is already quantized: there is no separate quantized variant.
        return onnx_dir, export_dir, export_dir, export_dir / "compiled"

    def _source_model_path(self) -> Path:
        for candidate in (self._onnx_dir / "onnx" / SOURCE_MODEL, self._onnx_dir / SOURCE_MODEL):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Expected {SOURCE_MODEL} @ '{self._onnx_dir}'")

    def _load_onnx(self) -> dict[str, onnx.ModelProto]:
        model = load_onnx_lazy(self._source_model_path())
        if not any(node.op_type == "DynamicQuantizeLinear" for node in model.graph.node):
            raise ValueError(
                f"'{self._source_model_path()}' is not dynamically quantized (no DynamicQuantizeLinear nodes)"
            )
        orig_ir = model.ir_version
        graph = gs.import_onnx(model)
        graph.name = "main"
        graph.cleanup(remove_unused_graph_inputs=True, remove_unused_node_outputs=True).toposort()
        model = gs.export_onnx(graph)
        model.ir_version = orig_ir
        return {"model": model}

    def _copy_runtime_assets(self, dst_dir, src_dir=None, *, include_npy_data: bool = True) -> None:
        super()._copy_runtime_assets(dst_dir, src_dir, include_npy_data=include_npy_data)
        # Record what this variant is, for the runners.
        info = {"model": self._hf_repo, "source": f"onnx/{SOURCE_MODEL}", "input_size": self._size, "variant": self._variant}
        (Path(dst_dir) / "depth_anything.json").write_text(json.dumps(info, indent=2) + "\n")

    def graph_edit_blocks(self) -> dict[str, list[EditSpec]]:
        nss = []
        if self._variant != "exact":
            nss.append(EditSpec("ReplaceErfGelu", ("tanh",)))
        nss += [
            EditSpec("ConvIntegerToMatMulInteger"),
            EditSpec("ReplaceScalarGatherWithSlice"),
            EditSpec("ReplaceLinearResizeWithMatMul"),
        ]
        return {"model.nss": nss}

    def _model_compile_flags(self, *, quantized: bool = False, compiler_path: str | os.PathLike | None = None) -> list[str]:
        flags = super()._model_compile_flags(quantized=quantized, compiler_path=compiler_path)
        if not flags:
            return flags
        if self._size <= STREAM_SCHEDULE_MAX_SIZE:
            return flags + ["--torq-prefetch-algorithm=stream-schedule"]
        return flags + ["--torq-prefetch-algorithm=none", f"--torq-max-nss-programs-size={LARGE_NSS_PROGRAMS_SIZE}"]

    def make_static(self):
        self._logger.info("(model) Making graph static for %dx%d input...", self._size, self._size)
        model = self.check_model(self._components["model"])
        editor = OnnxGraphEditor(gs.import_onnx(model), "model", self._onnx_export_dtype)
        editor.apply_fixed_input_shapes({INPUT_NAME: [1, 3, self._size, self._size]})
        for out in editor.graph.outputs:
            out.shape = None  # recomputed from the fixed input
        # Shape arithmetic on the image size (patch grid, positional-embedding interpolation, head sizes) becomes
        # constant; export_onnx's cleanup then folds the interpolated positional embedding itself.
        editor.freeze_shape_seeds()
        self._components["model"] = editor.to_onnx(override_ir=model.ir_version)

    @staticmethod
    def _move_final_upsample_after_output_convs(graph: gs.Graph) -> bool:
        """``Resize -> conv3x3 -> ReLU -> conv1x1 -> ReLU`` at the output becomes
        ``conv3x3 -> ReLU -> conv1x1 -> ReLU -> Resize``: the two convolutions cover the pre-upsample grid (about a
        third of the positions) and one channel is upsampled instead of 32. Not what the model was trained with:
        object edges come out slightly stair-stepped.
        """
        tail = graph.outputs[0]
        if len(tail.inputs) != 1 or tail.inputs[0].op != "Squeeze":
            return False
        squeeze = tail.inputs[0]
        last = squeeze.inputs[0]          # output of the final ReLU, [1,1,S,S]
        path, cur = [], last
        while len(cur.inputs) == 1:
            node = cur.inputs[0]
            if node.op == "Resize":
                break
            if node.op in ("Relu", "Cast", "DynamicQuantizeLinear", "ConvInteger"):
                nxt = node.inputs[0]
            elif node.op == "Add":      # bias: follow the non-constant operand
                operands = [t for t in node.inputs if isinstance(t, gs.Variable)]
                if len(operands) != 1:
                    return False
                nxt = operands[0]
            elif node.op == "Mul":      # dequantization: follow the accumulator, not the scalar scale
                operands = [t for t in node.inputs if isinstance(t, gs.Variable) and t.inputs and t.inputs[0].op == "Cast"]
                if len(operands) != 1:
                    return False
                nxt = operands[0]
            else:
                return False
            path.append(node)
            cur = nxt
        else:
            return False
        resize = cur.inputs[0]
        if resize.attrs.get("mode") != "linear" or sum(node.op == "ConvInteger" for node in path) != 2:
            return False
        sizes = resize.inputs[3] if len(resize.inputs) > 3 else None
        if not isinstance(sizes, gs.Constant) or len(cur.outputs) != 1:
            return False

        source, upsampled = resize.inputs[0], resize.outputs[0]
        rewire_consumers(list(upsampled.outputs), upsampled, source)     # convolutions read the low-resolution tensor
        for node in path:                                                # their shapes change: let inference redo them
            for t in node.outputs:
                t.shape = None
        new_sizes = sizes.values.copy()
        new_sizes[1] = 1
        resized = gs.Variable(f"{last.name}_upsampled", dtype=last.dtype, shape=[int(v) for v in new_sizes])
        resize.inputs[0] = last
        resize.inputs[3] = gs.Constant(f"{sizes.name}_single_channel", new_sizes)
        resize.outputs = [resized]
        squeeze.inputs[0] = resized
        return True

    def _apply_nss_edits(self, model_path: str | os.PathLike):
        model = load_onnx_lazy(model_path)
        editor = OnnxGraphEditor.from_onnx(
            model, "model", self._onnx_export_dtype, **self._editor_dump_kwargs(Path(model_path)),
        )
        if self._variant == "fastest":
            if not self._move_final_upsample_after_output_convs(editor.graph):
                raise ValueError("Could not find the 'Resize -> conv -> ReLU -> conv -> ReLU' tail of the depth head")
            editor._infer_shapes()
        editor.apply_specs(self.graph_edit_blocks()["model.nss"], self._harness)
        self._save_component_model(editor.to_onnx(override_ir=model.ir_version), model_path)

    def apply_post_static_patches(self, model_path: str | os.PathLike, _):
        self._apply_nss_edits(model_path)

    @staticmethod
    def _test_image(size: int, seed: int) -> np.ndarray:
        """A smooth synthetic scene (gradient + a few soft blobs), normalized like a real image."""
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        img = np.stack([yy, xx, 0.5 * (xx + yy)], 0)
        for _ in range(6):
            cy, cx, r = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.05, 0.25)
            blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
            img += blob[None] * rng.uniform(-0.8, 0.8, size=(3, 1, 1)).astype(np.float32)
        img = (img - img.mean()) / (img.std() + 1e-6)
        return img[None].astype(np.float32)

    def validate_onnx(self, n_iters: int = 3):
        """Compare the exported static model with the dynamic source at the same input size (onnxruntime)."""
        source = make_cpu_session(str(self._source_model_path()))
        exported = make_cpu_session(str(self._export_paths["model"]))
        # exact: only the Resize rewrite differs, by float rounding that the dynamic quantization then amplifies a
        # little; the other variants are approximations of the source graph.
        min_corr = 0.999 if self._variant == "exact" else 0.98
        for i in range(n_iters):
            x = self._test_image(self._size, i)
            ref = source.run(None, {INPUT_NAME: x})[0].reshape(-1)
            out = exported.run(None, {INPUT_NAME: x})[0].reshape(-1)
            corr = float(np.corrcoef(ref, out)[0, 1])
            err = float(np.abs(ref - out).mean() / max(float(ref.max() - ref.min()), 1e-6))
            self._logger.info("(model) Validation %d/%d: correlation %.5f, mean abs error %.2f%% of range", i + 1, n_iters, corr, 100 * err)
            if not corr >= min_corr:
                raise ValueError(
                    f"Exported model diverges from the source: correlation {corr:.4f} < {min_corr} (variant '{self._variant}')"
                )
        self._logger.info("(model) Validation passed")


def export_depth_anything_from_args(args: argparse.Namespace):
    configure_logging(args.logging)
    exporter = DepthAnythingModelExporter(
        args.size,
        args.variant,
        hf_repo=args.hf_repo,
        models_dir=args.models_dir,
        onnx_source_dir=args.onnx_source_dir,
        show_model_info=args.show_model_info,
        split_weights=args.split_weights,
    )
    exporter.set_graph_edit_harness(GraphEditHarness.from_args(args))
    if args.view_graph_edits:
        print(render_graph_edit_plan(exporter.describe_graph_edits()))
        return
    exporter.export_onnx(validate=not args.skip_validation, cleanup=not args.no_onnx_cleanup)
    if not args.skip_torq:
        exporter.export_torq(
            torq_compile_args=args.compile_flags or [],
            use_binary=args.use_binary,
            local_compile=args.local_compile,
            compiler_path=args.compiler_path,
        )


def main():
    parser = argparse.ArgumentParser(description="Export Depth Anything V2 to Torq")
    add_depth_anything_export_args(parser)
    export_depth_anything_from_args(parser.parse_args())


if __name__ == "__main__":
    main()
