# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from pathlib import Path

from torq.model_export.decoder import DecoderModelExporterBase
from torq.model_export.onnx import OnnxModelExporterBase


class _InMemoryModels:
    """Minimal concrete exporter serving in-memory components.

    ``setup_calls`` / ``load_calls`` stand in for the real exporters' source
    download and multi-GB ONNX read.
    """

    def __init__(self, root, components, dynamic_quantize=False, split_weights=False, *, static_models=False, **kwargs):
        self._root = Path(root)
        self._stub_components = dict(components)
        self.setup_calls = 0
        self.load_calls = 0
        super().__init__(
            "fp32", static_models, {}, self._root,
            dynamic_quantize=dynamic_quantize, split_weights=split_weights, **kwargs,
        )

    def _setup_dirs(self):
        self.setup_calls += 1
        export_dir = self._root / "export"
        quantize_dir = self._root / "quantize"
        variant_dir = quantize_dir if self._dynamic_quantize else export_dir
        return (
            self._root / "source",
            export_dir,
            quantize_dir,
            variant_dir / "compiled",
        )

    def _load_onnx(self):
        self.load_calls += 1
        return dict(self._stub_components)

    def make_static(self):
        pass

    def apply_post_static_patches(self, model_path, component):
        pass

    def validate_onnx(self, n_iters: int = 5):
        pass


class StubExporter(_InMemoryModels, OnnxModelExporterBase):
    pass


class StubDecoderExporter(_InMemoryModels, DecoderModelExporterBase):
    def __init__(self, root, components, *, context_length=256, static_models=True, **kwargs):
        super().__init__(root, components, context_length=context_length, static_models=static_models, **kwargs)
