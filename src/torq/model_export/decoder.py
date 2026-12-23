# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import re

from ..utils.compile import _resolve_compiler
from . import prefill
from .onnx import OnnxModelExporterBase

_NSS_BUDGET_FLAG = "--torq-max-nss-programs-size"


class DecoderModelExporterBase(OnnxModelExporterBase):
    """ONNX export with a token decoder and optional companion components."""

    def __init__(
        self,
        *args,
        context_length: int,
        decoder_component: str | None = "model",
        prefill_profile_repo: str | None = None,
        batch_prefill: bool | None = False,
        batch_prefill_sizes: tuple[int, ...] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._context_length = context_length
        self._decoder_component = decoder_component
        self._prefill_profile_repo = prefill_profile_repo
        self._set_batch_prefill(batch_prefill, batch_prefill_sizes)

    @property
    def _prefill_chunk_len(self) -> int | None:
        return None if self._symbolic_prefill else 1

    def _is_symbolic_decoder(self, component: str) -> bool:
        return self._symbolic_prefill and component == self._decoder_component

    def _optimizer_config(self, component):
        if self._is_symbolic_decoder(component):
            return None
        return super()._optimizer_config(component)

    def _verify_component_shapes(self, component, model):
        if self._is_symbolic_decoder(component):
            return prefill.validate_symbolic_decoder(model)
        return super()._verify_component_shapes(component, model)

    def _select_compile_flags_entry(self, data, version):
        if self._symbolic_prefill and version and "dev" in version and version not in data and data:
            # Supported branch wheels carry a 0.dev0 timestamp, not a release
            # version. Keep the model's current flags on this feature path.
            baseline = max(data, key=lambda value: tuple(map(int, re.findall(r"\d+", value))))
            self._logger.warning("Using %s model flags with development compiler %s", baseline, version)
            return {key: value for key, value in data[baseline].items() if key != "batch_prefill"}
        return super()._select_compile_flags_entry(data, version)

    def _prefill_profile(self, entry):
        if not self._symbolic_prefill or not self._prefill_profile_repo:
            return {}
        profiles = entry.get("batch_prefill", {}).get(self._prefill_profile_repo, {})
        precision = self._component_precision.get(self._decoder_component, self._model_dtype)
        return profiles.get(precision, {}).get(str(self._context_length), {})

    def _compile_flags(self, components, entry, compiler_path, user_flags):
        flags, defaults = super()._compile_flags(components, entry, compiler_path, user_flags)
        profile = self._prefill_profile(entry)
        for component, args in flags.items():
            flags[component] = self._decoder_compile_flags(args, component, compiler_path, user_flags, profile=profile)
        return flags, flags.get(self._decoder_component, defaults)

    def _stage_compiled_assets(self, roots, compiler_args):
        super()._stage_compiled_assets(roots, compiler_args)
        # Synaptics model repositories distinguish trimmed heads by filename.
        head = self._torq_dir / "lm_head.vmfb"
        if head.exists() and any((root / "token_id_lut.npy").exists() for root in (*roots, self._torq_dir)):
            trimmed = head.replace(head.with_suffix(".vmfb.trim"))
            self._logger.info("(Torq-export) Trimmed-vocabulary LM head: '%s'", trimmed)

    def _set_batch_prefill(self, enabled, sizes):
        """Select one symbolic decoder and its explicit sizes (none: use a profile or probe at compile time)."""
        if enabled is not None and type(enabled) is not bool:
            raise ValueError("batch_prefill is boolean; use batch_prefill_sizes for token counts")
        self._symbolic_prefill = bool(enabled or sizes)
        self._batch_prefill_sizes = prefill.canonical_sizes(sizes) if sizes else ()
        if self._symbolic_prefill and not self._static_models:
            raise ValueError("batch prefill requires decoder conversion; remove --dynamic-models")
        if self._symbolic_prefill and self._decoder_component is None:
            raise ValueError("batch prefill uses one decoder; remove --split-model and use optional --split-lm-head")
        if self._batch_prefill_sizes and max(self._batch_prefill_sizes) > self._context_length:
            raise ValueError("batch sizes cannot exceed --context-length")

    def configure_batch_prefill(self, args):
        """Resolve CLI defaults before any export directory is modified."""
        if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in getattr(args, "compile_flags", ()) or ()):
            raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
        sizes = args.batch_prefill_sizes
        supported = self._static_models and self._decoder_component is not None
        self._set_batch_prefill(args.batch_prefill and supported and not args.skip_torq, sizes)
        if not self._symbolic_prefill or args.skip_torq or getattr(args, "view_graph_edits", False):
            return
        try:
            prefill.check_batch_prefill_compiler(args.compiler_path)
        except ValueError as error:
            if sizes:
                raise
            self._logger.warning("Batch prefill is disabled: %s", error)
            self._symbolic_prefill = False

    def _decoder_compile_flags(self, flags, component, compiler_path=None, user_flags=(), *, profile=None):
        if any(flag.split("=", 1)[0] == "--torq-batch-sizes" for flag in flags):
            raise ValueError("set batch sizes through --batch-prefill-sizes, not --compile-flags")
        if not self._symbolic_prefill:
            return flags
        target_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        target_parser.add_argument("--torq-hw", default="SL2610")
        chip = target_parser.parse_known_args(flags)[0].torq_hw
        if profile is None or chip.upper() != "SL2610":
            profile = {}
        nss_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        nss_parser.add_argument(_NSS_BUDGET_FLAG)
        user_budget = nss_parser.parse_known_args(user_flags)[0].torq_max_nss_programs_size
        common = profile.get("common", ())
        if common:
            _, flags = nss_parser.parse_known_args(flags)
            flags.extend(common if user_budget is None else [f"{_NSS_BUDGET_FLAG}={user_budget}"])
        if component != self._decoder_component:
            return flags
        prefill.check_batch_prefill_compiler(compiler_path)
        # Affected compiler builds need this to preserve the dynamic state outputs.
        binding_flag = "--iree-scheduling-optimize-bindings"
        binding_options = [flag for flag in flags if flag.split("=", 1)[0] == binding_flag]
        if any(option not in (f"{binding_flag}=false", f"{binding_flag}=0") for option in binding_options):
            raise ValueError("symbolic decoder outputs require --iree-scheduling-optimize-bindings=false with this compiler")
        if user_budget is None and not common:
            _, flags = nss_parser.parse_known_args(flags)
            if chip.upper() == "SL2610":
                # The compiler's default budget can run out when a decoder
                # contains several specializations of its dispatches.
                flags.append(f"{_NSS_BUDGET_FLAG}={32 * 1024 * 1024}")
        flags = [flag for flag in flags if flag.split("=", 1)[0] != binding_flag]
        flags.append(f"{binding_flag}=false")
        sizes = self._batch_prefill_sizes
        if not sizes:
            preset = profile.get("decoder", ())
            if preset:
                self._logger.info("Using release batch-prefill flags: %s", " ".join(preset))
                return [*flags, *preset]
            # Probe with the flags the decoder is finally compiled with.
            from .prefill_sizes import recommend
            model_path = self._export_paths[component]
            self._logger.info("Probing batch-prefill sizes for %s", model_path.name)
            report = recommend(model_path, context_length=self._context_length,
                               tool=_resolve_compiler(compiler_path), chip=chip, compiler_options=flags,
                               work_dir=self._models_dir / "prefill-probes", exclude_lm_head=True)
            if report is None or not report.chosen:
                raise ValueError("size probing found no supported sizes; provide --batch-prefill-sizes explicitly")
            sizes = prefill.canonical_sizes(report.chosen)
        sizes = ",".join(map(str, sizes))
        self._logger.info("Compiling batch-prefill sizes %s", sizes)
        return [*flags, f"--torq-batch-sizes={sizes}"]
