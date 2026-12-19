# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

from ...inference.runners import (
    InferenceRunner,
    ORTInferenceRunner,
)
from ...inference.transformers import (
    DecoderOnlyConfig,
    DynamicDecoderOnlyRunner,
    StaticDecoderOnlyRunner,
)


DEFAULT_HF_REPO = "Qwen/Qwen3-0.6B"


def _resolve_asset_path(
    model_path: str | os.PathLike,
    asset_name: str,
    repo_id: str | None,
) -> str:
    local_path = Path(model_path).parent / asset_name
    if local_path.exists():
        return str(local_path)

    if hf_hub_download is None:
        raise RuntimeError(
            "huggingface_hub Python API is not available in this environment"
        )

    repo_id = repo_id or DEFAULT_HF_REPO

    try:
        return hf_hub_download(repo_id, asset_name, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id, asset_name)


def _load_tokenizer(tokenizer_path: str | os.PathLike):
    if Tokenizer is None:
        raise RuntimeError(
            "tokenizers Python API is not available in this environment"
        )

    return Tokenizer.from_file(str(tokenizer_path))


@dataclass(frozen=True)
class ModelConfig(DecoderOnlyConfig):
    @classmethod
    def from_json_config(
        cls,
        json_file: str | os.PathLike,
    ) -> "ModelConfig":
        with open(json_file, encoding="utf-8") as file:
            config = json.load(file)

        try:
            return cls(
                config["num_hidden_layers"],
                config["num_key_value_heads"],
                # Qwen2/Qwen2.5 configs omit head_dim; derive it like HF does.
                config.get(
                    "head_dim",
                    config["hidden_size"] // config["num_attention_heads"],
                ),
                config["bos_token_id"],
                config["eos_token_id"],
                config.get("pad_token_id"),
                False,
            )
        except KeyError as error:
            raise ValueError(
                f"Model config missing required metadata: {error}"
            ) from error


class QwenBase:
    def _init_model_metadata(self) -> None:
        pass

    def _tokenize_input(
        self,
        input_text: str,
        role: str | None = None,
    ) -> list[int]:
        del role
        return self._tokenizer.encode(input_text).ids
 
    def _prepare_run_input_tokens(self, input_text: str) -> list[int]:
        chat_prompt = (
            "<|im_start|>user\n"
            f"{input_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return self._tokenize_input(chat_prompt)

    def _warmup_tokens(self) -> list[int]:
        return [self._bos_token_id]

    def _stop_decoding(
        self,
        next_token: int,
        generated_tokens: list[int],
    ) -> bool:
        del generated_tokens
        return next_token == self._eos_token_id


class QwenDynamic(QwenBase, DynamicDecoderOnlyRunner):
    def __init__(
        self,
        model: InferenceRunner,
        max_prompt_tokens: int | None = None,
        max_new_tokens: int | None = None,
        repo_id: str | None = None,
    ):
        config_path = _resolve_asset_path(
            model.model_path,
            "config.json",
            repo_id,
        )
        tokenizer_path = _resolve_asset_path(
            model.model_path,
            "tokenizer.json",
            repo_id,
        )

        DynamicDecoderOnlyRunner.__init__(
            self,
            model,
            ModelConfig.from_json_config(config_path),
            max_prompt_tokens,
            max_new_tokens,
            _load_tokenizer(tokenizer_path),
            None,
            include_position_ids=True,
        )

    @classmethod
    def from_onnx(
        cls,
        model_path: str | os.PathLike,
        max_inp_len: int | None = None,
        max_new_tokens: int | None = None,
        n_threads: int | None = None,
        repo_id: str | None = None,
    ) -> "QwenDynamic":
        return cls(
            ORTInferenceRunner(
                model_path,
                n_threads=n_threads,
            ),
            max_prompt_tokens=max_inp_len,
            max_new_tokens=max_new_tokens,
            repo_id=repo_id,
        )


class QwenStatic(QwenBase, StaticDecoderOnlyRunner):
    def __init__(
        self,
        model: InferenceRunner,
        max_prompt_tokens: int,
        context_length: int,
        repo_id: str | None = None,
        combined_kv_io: bool = True,
        lm_head: InferenceRunner | None = None,
    ):
        config_path = _resolve_asset_path(
            model.model_path,
            "config.json",
            repo_id,
        )
        tokenizer_path = _resolve_asset_path(
            model.model_path,
            "tokenizer.json",
            repo_id,
        )

        token_embeddings = None
        token_id_lut = None

        if lm_head is not None:
            model_dir = Path(model.model_path).parent
            embeddings_path = model_dir / "token_embeddings.npy"
            token_lut_path = model_dir / "token_id_lut.npy"

            if not embeddings_path.exists():
                raise FileNotFoundError(
                    f"Split Qwen LM head requires {embeddings_path}"
                )

            if not token_lut_path.exists():
                raise FileNotFoundError(
                    f"Split Qwen LM head requires {token_lut_path}"
                )

            token_embeddings = np.load(
                embeddings_path,
                mmap_mode="r",
            )
            token_id_lut = np.load(token_lut_path)

        StaticDecoderOnlyRunner.__init__(
            self,
            model,
            ModelConfig.from_json_config(config_path),
            max_prompt_tokens,
            context_length,
            _load_tokenizer(tokenizer_path),
            None,
            combined_kv_io=combined_kv_io,
            token_embeddings=token_embeddings,
            token_id_lut=token_id_lut,
            lm_head=lm_head,
        )

    @classmethod
    def from_onnx(cls, model_path: str | os.PathLike, context_length: int, max_inp_len: int | None = None, n_threads: int | None = None, repo_id: str | None = None, combined_kv_io: bool = True) -> "QwenStatic":
        model_path = Path(model_path)
        lm_head_path = model_path.parent / "lm_head.onnx"
        lm_head = ORTInferenceRunner(lm_head_path, n_threads=n_threads) if lm_head_path.exists() else None
        return cls(ORTInferenceRunner(model_path, n_threads=n_threads), max_prompt_tokens=max_inp_len, context_length=context_length, repo_id=repo_id, combined_kv_io=combined_kv_io, lm_head=lm_head)
