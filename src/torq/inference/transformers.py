# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Synaptics Incorporated.

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .runners import InferenceRunner, ORTInferenceRunner


@dataclass(frozen=True)
class DecoderOnlyConfig:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    bos_token_id: int
    eos_token_id: int | list[int]
    pad_token_id: int | None = None
    instruct_model: bool = False


class DecoderOnlyRunner(ABC):
    def __init__(
        self,
        model: InferenceRunner,
        config: DecoderOnlyConfig,
        max_prompt_tokens: int | None,
        max_gen_tokens: int | None,
        tokenizer,
        sys_prompt: str | None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self._logger = logging.getLogger(self.__class__.__name__)
        self._model = model
        self._max_prompt_tokens = max_prompt_tokens
        self._max_gen_tokens = max_gen_tokens
        self._tokenizer = tokenizer
        self._sys_prompt = sys_prompt
        self._max_total_tokens = self._calc_max_total_tokens(
            self._max_prompt_tokens, self._max_gen_tokens
        )
        self._max_user_tokens: int | None = None
        self._temperature = temperature
        self._top_p = top_p

        self._n_layers: int = config.n_layers
        self._n_kv_heads: int = config.n_kv_heads
        self._head_dim: int = config.head_dim
        self._instruct_model: bool = config.instruct_model
        self._bos_token_id: int = config.bos_token_id
        # Keep the primary EOS for display and honor every configured stop ID.
        eos_token_id = config.eos_token_id
        self._eos_token_ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
        self._eos_token_id: int = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        self._bos_token: str = self._tokenizer.decode(
            [self._bos_token_id], skip_special_tokens=False
        )
        self._eos_token: str = self._tokenizer.decode(
            [self._eos_token_id], skip_special_tokens=False
        )
        self._init_model_metadata()
        self._logger.info("Loaded model '%s'", str(self._model.model_path))

        self._n_tokens_gen: int = 0
        self._infer_times: deque[float] = deque(maxlen=100)
        self._kv_cache = self._init_cache()
        self._warmup_len = self.warmup() if self._instruct_model else 0
        self._reset_cache_state = deepcopy(self._kv_cache)

    @property
    def last_infer_time(self) -> float:
        return self._infer_times[-1] if self._infer_times else 0.0

    @property
    def avg_infer_time(self) -> float:
        return (sum(self._infer_times) / len(self._infer_times)) if self._infer_times else 0.0

    @property
    def max_inp_len(self) -> int | None:
        return self._max_user_tokens if self._max_user_tokens is not None else self._max_prompt_tokens

    def _init_model_metadata(self):
        pass

    @abstractmethod
    def _init_cache(self) -> dict[str, np.ndarray]: ...

    # Read-only caches that hold only the last rows of a sliding window. The new rows
    # of a step wrap around them at ``position % capacity``.
    _ring_caches: frozenset[str] = frozenset()

    def _update_cache(self, new_values: list[np.ndarray], start_pos: int):
        row_axis = next((a for cache, value in zip(self._kv_cache.values(), new_values)
                         for a, (n, c) in enumerate(zip(value.shape, cache.shape)) if n < c), None)
        for k, v in zip(self._kv_cache.keys(), new_values):
            cache = self._kv_cache[k]
            ring = k in self._ring_caches
            rows_axis = next((a for a, (n, c) in enumerate(zip(v.shape, cache.shape)) if n < c), None)
            if ring:
                rows_axis = row_axis if row_axis is not None else 1
            if rows_axis is None:
                self._kv_cache[k] = v
            else:
                # Read-only KV cache graphs output only the new rows.
                index = [slice(None)] * cache.ndim
                length, count = cache.shape[rows_axis], v.shape[rows_axis]
                if ring and count > length and getattr(self, "_batch_prefill_sizes", ()):
                    # Only the final capacity rows survive a chunk larger than the ring.
                    source = [slice(None)] * v.ndim
                    source[rows_axis] = slice(count - length, count)
                    v = v[tuple(source)]
                    start_pos_for_cache = start_pos + count - length
                    count = length
                else:
                    start_pos_for_cache = start_pos
                offset = start_pos_for_cache % length if ring else start_pos
                if start_pos < 0 or count > length or (offset + count > length and not ring):
                    raise ValueError("KV cache write exceeds capacity")
                first = min(count, length - offset)
                source = [slice(None)] * v.ndim
                index[rows_axis], source[rows_axis] = slice(offset, offset + first), slice(0, first)
                cache[tuple(index)] = v[tuple(source)]
                if first < count:
                    index[rows_axis], source[rows_axis] = slice(0, count - first), slice(first, count)
                    cache[tuple(index)] = v[tuple(source)]

    @abstractmethod
    def _llm_step(self, token: int, curr_seq_len: int) -> tuple[int, list[np.ndarray]]: ...

    @abstractmethod
    def _stop_decoding(self, next_token: int, gen_tokens: list[int]) -> bool: ...

    @abstractmethod
    def _run(self, input: list[int], max_gen_tokens: int | None = None) -> list[int]: ...

    @abstractmethod
    def _tokenize_input(self, input: str, role: str | None = None) -> list[int]: ...

    @staticmethod
    def _calc_max_total_tokens(max_prompt_tokens: int | None, max_gen_tokens: int | None) -> int | None:
        if isinstance(max_prompt_tokens, (int, float)) and isinstance(max_gen_tokens, (int, float)):
            return int(max_prompt_tokens + max_gen_tokens)
        return None

    def _reset_cache(self):
        self._kv_cache.update(deepcopy(self._reset_cache_state))

    def _format_input_tokens(self, input: list[int]) -> list[int]:
        """Cap the prompt at ``max_inp_len``.

        This is a cap, not a pad target: decoder-only exports bake the causal
        mask in (static) or feed it as all-ones (dynamic, one token per step),
        so right-padding with ``pad_token_id`` would be attended over as real
        content and degenerate the output (E-11).
        """
        max_len = self.max_inp_len
        if isinstance(max_len, int) and len(input) > max_len:
            self._logger.warning("Truncating input from %d to %d", len(input), max_len)
            input = input[: max_len]

        return input

    def sample_next_token(
        self,
        logits: np.ndarray,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> int:
        x = logits.astype(np.float64)
        temperature = temperature or self._temperature
        top_p = top_p or self._top_p
        if temperature <= 0:
            return int(x.argmax())

        x = x / temperature
        x = x - x.max()
        probs = np.exp(x)
        probs = probs / probs.sum()
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cdf = np.cumsum(sorted_probs)
        cut = np.searchsorted(cdf, top_p) + 1
        keep = order[:cut]
        kept_probs = probs[keep]
        kept_probs = kept_probs / kept_probs.sum()

        return int(np.random.choice(keep, p=kept_probs))

    def _prefill_prompt(self, prompt_tokens: list[int], start_seq_len: int = 0) -> tuple[int, int]:
        num_tokens_gen = start_seq_len
        next_token: int | None = None
        for token in prompt_tokens:
            next_token, cache = self._llm_step(token, num_tokens_gen)
            self._update_cache(cache, num_tokens_gen)
            num_tokens_gen += 1
        return next_token, num_tokens_gen

    def _prepare_run_input_tokens(self, input: str) -> list[int]:
        return self._tokenize_input(input, "user")

    def _warmup_tokens(self) -> list[int]:
        return self._tokenize_input(self._sys_prompt, "system")

    def run(self, input: str, max_gen_tokens: int | None = None, *, skip_special_tokens: bool = True) -> str:
        self._reset_cache()
        inp_tokens = self._prepare_run_input_tokens(input)
        st = time.perf_counter_ns()
        out_tokens = self._run(inp_tokens, max_gen_tokens)
        output = self._tokenizer.decode(out_tokens, skip_special_tokens=skip_special_tokens)
        et = time.perf_counter_ns()
        self._infer_times.append(et - st)
        return output

    def warmup(self) -> int:
        if not self._instruct_model:
            self._logger.warning("Not an instruct model, skipping system prompt warm-up")
            return 0
        sys_tokens = self._warmup_tokens()
        if isinstance(self._max_prompt_tokens, int):
            if len(sys_tokens) > self._max_prompt_tokens:
                self._logger.warning(
                    "Truncating system prompt from %d to %d",
                    len(sys_tokens),
                    self.max_inp_len,
                )
                sys_tokens = sys_tokens[: self._max_prompt_tokens]
            self._max_user_tokens = max(0, self._max_prompt_tokens - len(sys_tokens))
            if self._max_user_tokens < 1:
                self._logger.warning("No tokens left for user prompt")
        warmup_len = len(sys_tokens)
        self._prefill_prompt(sys_tokens, start_seq_len=0)
        if self._max_user_tokens is not None:
            self._logger.debug(
                "Warm-up complete: %d tokens consumed by system prompt, %d tokens remaining for user input",
                warmup_len,
                self._max_user_tokens,
            )
        else:
            self._logger.debug(
                "Warm-up complete: %d tokens consumed by system prompt",
                warmup_len,
            )
        return warmup_len


class DynamicDecoderOnlyRunner(DecoderOnlyRunner):
    def __init__(
        self,
        model: InferenceRunner,
        config: DecoderOnlyConfig,
        max_prompt_tokens: int | None,
        max_gen_tokens: int | None,
        tokenizer,
        sys_prompt: str | None,
        *,
        include_position_ids: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self._include_position_ids = include_position_ids
        super().__init__(
            model,
            config,
            max_prompt_tokens,
            max_gen_tokens,
            tokenizer,
            sys_prompt,
            temperature=temperature,
            top_p=top_p,
        )

    def _init_cache(self) -> dict[str, np.ndarray]:
        return {
            f"past_key_values.{i}.{typ}": np.zeros(
                (1, self._n_kv_heads, 0, self._head_dim), dtype=np.float32
            )
            for i in range(self._n_layers)
            for typ in ("key", "value")
        }

    def _llm_step(self, token: int, curr_seq_len: int) -> tuple[int, list[np.ndarray]]:
        input_ids = np.array([[token]], dtype=np.int64)
        attn_mask = np.ones([1, curr_seq_len + 1], dtype=np.int64)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
        }
        if self._include_position_ids:
            inputs["position_ids"] = np.array([[curr_seq_len]], dtype=np.int64)
        inputs.update(self._kv_cache)
        logits, *cache = self._model.infer(inputs)
        next_token = self.sample_next_token(logits[0, -1])
        return next_token, cache

    def _run(
        self,
        inp_tokens: list[int],
        max_gen_tokens: int | None = None,
    ) -> list[int]:
        self._max_gen_tokens = max_gen_tokens or self._max_gen_tokens
        inp_tokens = self._format_input_tokens(inp_tokens)
        next_token, curr_seq_len = self._prefill_prompt(inp_tokens, start_seq_len=self._warmup_len)
        gen_tokens = [next_token]
        while next_token not in self._eos_token_ids and not self._stop_decoding(next_token, gen_tokens):
            if isinstance(self._max_gen_tokens, int) and len(gen_tokens) >= self._max_gen_tokens:
                self._logger.warning("Max generation tokens reached, stopping early")
                break
            next_token, cache = self._llm_step(next_token, curr_seq_len)
            self._update_cache(cache, curr_seq_len)
            gen_tokens.append(next_token)
            curr_seq_len += 1
        self._n_tokens_gen = len(gen_tokens)
        return gen_tokens


class StaticDecoderOnlyRunner(DecoderOnlyRunner):
    def __init__(
        self,
        model: InferenceRunner,
        config: DecoderOnlyConfig,
        max_prompt_tokens: int,
        max_gen_tokens: int,
        tokenizer,
        sys_prompt: str | None,
        *,
        combined_kv_io: bool = True,
        token_embeddings: np.ndarray | None = None,
        token_id_lut: np.ndarray | None = None,
        lm_head: InferenceRunner | None = None,
        prefill_model: InferenceRunner | None = None,
        prefill_size: int | None = None,
        hidden_states_name: str = "last_hidden_states",
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self._combined_kv_io = combined_kv_io
        self._token_embeddings = token_embeddings
        self._token_id_lut = token_id_lut
        self._lm_head = lm_head
        if (prefill_model is None) != (prefill_size is None):
            raise ValueError("prefill_model and prefill_size must be provided together")
        if prefill_size is not None and prefill_size < 1:
            raise ValueError(f"prefill_size must be positive, got {prefill_size}")
        self._prefill_model = prefill_model
        self._prefill_size = prefill_size
        self._batch_prefill_sizes = batch_prefill_sizes(model)
        if self._batch_prefill_sizes and prefill_model is not None:
            raise ValueError("one-function batch prefill cannot use a companion prefill model")
        self._hidden_states_name = hidden_states_name
        # The KV cache length; `_run` lowers `_max_gen_tokens` per call.
        self._context_len = max_gen_tokens
        super().__init__(
            model,
            config,
            max_prompt_tokens,
            max_gen_tokens,
            tokenizer,
            sys_prompt,
            temperature=temperature,
            top_p=top_p,
        )

    def _kv_cache_zeros(self, name: str, dtype=np.float32) -> np.ndarray:
        """Zeros in the shape of the model's ``name`` cache input; time-major combined K/V if unknown."""
        shape = self._model.input_shapes.get(name)
        if shape is None:
            shape = [1, self._max_gen_tokens, 2 * self._n_kv_heads, self._head_dim]
        return np.zeros(shape, dtype=dtype)

    def _init_cache(self) -> dict[str, np.ndarray]:
        if self._combined_kv_io:
            return {
                name: self._kv_cache_zeros(name)
                for name in (f"past_key_values.{i}.key_value" for i in range(self._n_layers))
            }
        return {
            f"past_key_values.{i}.{typ}": np.zeros(
                [1, self._n_kv_heads, self._max_gen_tokens, self._head_dim],
                dtype=np.float32,
            )
            for i in range(self._n_layers)
            for typ in ("key", "value")
        }

    def _llm_tokens_step(
        self,
        model: InferenceRunner,
        tokens: list[int],
        curr_seq_len: int,
        sample: bool = True,
    ) -> tuple[int | None, list[np.ndarray]]:
        token_ids = np.asarray(tokens, dtype=np.int64)
        if isinstance(self._token_embeddings, np.ndarray):
            inputs = {
                "token_embedding": np.expand_dims(self._token_embeddings[token_ids], axis=0)
            }
        else:
            inputs = {
                "input_ids": np.expand_dims(token_ids, axis=0)
            }
        pos_ids = np.array([[curr_seq_len]], dtype=np.int64)
        inputs.update({
            "position_ids": pos_ids,
            **self._kv_cache,
        })
        logits, *cache = model.infer(inputs)
        if not sample:
            return None, cache
        if self._lm_head is not None:
            # With a split LM head the first output is the hidden state, not
            # logits; run it through the standalone head to get the logits.
            logits = self._lm_head.infer({self._hidden_states_name: logits[:, -1:]})[0]
        next_token = self.sample_next_token(logits[0, -1])
        if self._token_id_lut is not None:
            if next_token >= len(self._token_id_lut):
                raise RuntimeError(
                    f"Sampled compact token index {next_token} outside token ID LUT "
                    f"with {len(self._token_id_lut)} entries"
                )
            next_token = int(self._token_id_lut[next_token])
        return next_token, cache

    def _llm_step(self, token: int, curr_seq_len: int) -> tuple[int, list[np.ndarray]]:
        if self._batch_prefill_sizes and (curr_seq_len < 0 or (self._context_len is not None and curr_seq_len >= self._context_len)):
            raise ValueError("decode exceeds the decoder context capacity")
        return self._llm_tokens_step(self._model, [token], curr_seq_len)

    def _prefill_prompt(self, prompt_tokens: list[int], start_seq_len: int = 0) -> tuple[int, int]:
        if self._batch_prefill_sizes:
            if start_seq_len < 0 or (self._context_len is not None and start_seq_len + len(prompt_tokens) > self._context_len):
                raise ValueError("prompt exceeds the decoder context capacity")
            position, consumed, next_token = start_seq_len, 0, None
            while consumed < len(prompt_tokens):
                size = max(s for s in self._batch_prefill_sizes if s <= len(prompt_tokens) - consumed)
                next_token, cache = self._llm_tokens_step(self._model, prompt_tokens[consumed:consumed + size], position,
                                                          sample=consumed + size == len(prompt_tokens))
                self._update_cache(cache, position)
                consumed += size
                position += size
            return next_token, position
        if self._prefill_model is None or self._prefill_size is None:
            return super()._prefill_prompt(prompt_tokens, start_seq_len)

        curr_seq_len = start_seq_len
        next_token: int | None = None
        chunk_start = 0
        while chunk_start + self._prefill_size <= len(prompt_tokens):
            chunk = prompt_tokens[chunk_start:chunk_start + self._prefill_size]
            next_token, cache = self._llm_tokens_step(
                self._prefill_model,
                chunk,
                curr_seq_len,
            )
            self._update_cache(cache, curr_seq_len)
            chunk_start += self._prefill_size
            curr_seq_len += self._prefill_size

        if chunk_start < len(prompt_tokens):
            next_token, curr_seq_len = super()._prefill_prompt(
                prompt_tokens[chunk_start:],
                start_seq_len=curr_seq_len,
            )
        return next_token, curr_seq_len

    def _run(
        self,
        inp_tokens: list[int],
        max_gen_tokens: int | None = None,
    ) -> list[int]:
        if isinstance(max_gen_tokens, int) and 0 <= max_gen_tokens < self._max_gen_tokens:
            self._max_gen_tokens = max_gen_tokens
        inp_tokens = self._format_input_tokens(inp_tokens)
        next_token, curr_seq_len = self._prefill_prompt(inp_tokens, start_seq_len=self._warmup_len)
        gen_tokens = [next_token]
        while next_token not in self._eos_token_ids and not self._stop_decoding(next_token, gen_tokens):
            if curr_seq_len >= self._max_gen_tokens:
                self._logger.warning("Max generation tokens reached, stopping early")
                break
            next_token, cache = self._llm_step(next_token, curr_seq_len)
            self._update_cache(cache, curr_seq_len)
            gen_tokens.append(next_token)
            curr_seq_len += 1
        self._n_tokens_gen = len(gen_tokens)
        return gen_tokens


@dataclass(frozen=True)
class EncoderDecoderConfig:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    start_token_id: int
    end_token_id: int
    encoder_pad_id: int


class EncoderDecoderRunner(ABC):
    def __init__(
        self,
        config: EncoderDecoderConfig,
        max_inp_len: int | None,
        combined_kv_io: bool = False,
    ):
        self._logger = logging.getLogger(self.__class__.__name__)
        self._max_inp_len = max_inp_len
        self._combined_kv_io = combined_kv_io
        self._n_layers: int = config.n_layers
        self._n_kv_heads: int = config.n_kv_heads
        if self._combined_kv_io:
            self._n_kv_heads *= 2
        self._head_dim: int = config.head_dim
        self._start_token_id: int = config.start_token_id
        self._end_token_id: int = config.end_token_id
        self._encoder_pad_id: int = config.encoder_pad_id
        self._n_tokens_gen: int = 0
        self._infer_times: deque[int] = deque(maxlen=100)
        self._kv_cache = self._init_cache()
        self._all_cache_names: list[str] = list(self._kv_cache)
        self._dec_cache_names: list[str] = [
            k for k in self._all_cache_names if "encoder" not in k
        ]

    @property
    def last_infer_time(self) -> float:
        return self._infer_times[-1] if self._infer_times else 0.0

    @property
    def avg_infer_time(self) -> float:
        return (sum(self._infer_times) / len(self._infer_times)) if self._infer_times else 0.0

    @property
    def max_inp_len(self) -> int | None:
        return self._max_inp_len

    def _init_cache(self) -> dict[str, np.ndarray]:
        if self._combined_kv_io:
            return {
                f"past_key_values.{i}.{a}.key_value": np.zeros(
                    (1, self._n_kv_heads, 1, self._head_dim),
                    dtype=np.float32,
                )
                for i in range(self._n_layers)
                for a in ("decoder", "encoder")
            }
        return {
            f"past_key_values.{i}.{a}.{b}": np.zeros(
                (1, self._n_kv_heads, 1, self._head_dim), dtype=np.float32
            )
            for i in range(self._n_layers)
            for a in ("decoder", "encoder")
            for b in ("key", "value")
        }

    def _size_input(self, input: np.ndarray) -> np.ndarray:
        input = input.flatten()
        if len(input) > self._max_inp_len:
            self._logger.warning("Truncating input from %d to %d", len(input), self.max_inp_len)
            input = input[: self._max_inp_len]
        elif len(input) < self._max_inp_len:
            self._logger.info("Padding input from %d to %d", len(input), self.max_inp_len)
            input = np.pad(
                input,
                (0, self._max_inp_len - len(input)),
                constant_values=self._encoder_pad_id,
            )
        return input.reshape((1, self._max_inp_len))

    @abstractmethod
    def run(self, input: np.ndarray, max_tokens: int | None = None) -> np.ndarray: ...


class DynamicEncoderDecoderRunner(EncoderDecoderRunner):
    def __init__(
        self,
        encoder: InferenceRunner,
        decoder: InferenceRunner,
        config: EncoderDecoderConfig,
        max_inp_len: int | None = None,
        *,
        decoder_log_name: str = "decoder",
    ):
        super().__init__(config, max_inp_len, combined_kv_io=False)
        self._encoder = encoder
        self._logger.info("Loaded encoder '%s'", str(self._encoder.model_path))
        self._decoder = decoder
        self._logger.info("Loaded %s '%s'", decoder_log_name, str(self._decoder.model_path))

    def _update_cache(self, new_values: list[np.ndarray], *, update_all: bool = False):
        for k, v in zip(self._kv_cache.keys(), new_values):
            if update_all or "decoder" in k:
                self._kv_cache[k] = v

    def _run_decoder(
        self,
        input_tokens: list[int],
        encoder_out: np.ndarray,
        *,
        seq_len: int,
    ) -> tuple[int, list[np.ndarray]]:
        input_ids = np.array([input_tokens], dtype=np.int64)
        decoder_inputs = {
            "input_ids": input_ids,
            "encoder_hidden_states": encoder_out,
            **self._kv_cache,
            "use_cache_branch": np.array([seq_len > 0], dtype=np.bool_),
        }
        logits, *cache = self._decoder.infer(decoder_inputs)
        next_token = logits[0, -1].argmax().item()
        return next_token, cache

    def run(
        self,
        input: np.ndarray,
        max_tokens: int | None = None,
    ) -> np.ndarray:
        self._n_tokens_gen = 0
        if max_tokens is None:
            max_tokens = int((input.shape[-1] / 16000) * 6)
        if isinstance(self.max_inp_len, int):
            input = self._size_input(input)

        st = time.time()
        next_token = self._start_token_id
        tokens = [next_token]
        encoder_out = self._encoder.infer({"input_values": input})[0].astype(np.float32)

        for i in range(max_tokens):
            next_token, cache = self._run_decoder([next_token], encoder_out, seq_len=i)
            self._update_cache(cache, update_all=i < 1)

            self._n_tokens_gen += 1
            tokens.append(next_token)
            if next_token == self._end_token_id:
                break

        self._infer_times.append(time.time() - st)
        return np.array([tokens])


class StaticEncoderDecoderRunner(EncoderDecoderRunner):
    def __init__(
        self,
        encoder: InferenceRunner,
        gen_encoder_cache: InferenceRunner | None,
        decoder: InferenceRunner,
        config: EncoderDecoderConfig,
        max_inp_len: int,
        max_dec_len: int,
        preprocessor: InferenceRunner | None = None,
        *,
        combined_kv_io: bool = True,
        token_embeddings: np.ndarray | None = None,
    ):
        super().__init__(config, max_inp_len, combined_kv_io)
        self._encoder = encoder
        self._logger.info("Loaded encoder '%s'", str(self._encoder.model_path))
        self._gen_encoder_cache = gen_encoder_cache
        if self._gen_encoder_cache is not None:
            self._logger.info("Loaded gen_encoder_cache '%s'", str(self._gen_encoder_cache.model_path))
        else:
            self._logger.info("Encoder cache folded into encoder")
        self._decoder = decoder
        self._logger.info("Loaded decoder '%s'", str(self._decoder.model_path))
        self._preprocessor = preprocessor
        if self._preprocessor is not None:
            self._logger.info("Loaded preprocessor '%s'", str(self._preprocessor.model_path))
        self._max_dec_len = max_dec_len
        self._dec_cache_shapes: dict[str, tuple[int, ...]] = {
            cache_name: (1, self._n_kv_heads, self._max_dec_len, self._head_dim)
            for cache_name in self._dec_cache_names
        }
        for cache_name, shape in self._dec_cache_shapes.items():
            self._kv_cache[cache_name] = np.zeros(shape, dtype=np.float32)
        self._token_embeddings = token_embeddings

    def _pad_cache_tensor(
        self,
        cache_name: str,
        cache_values: np.ndarray,
    ) -> np.ndarray:
        if not (req_shape := self._dec_cache_shapes.get(cache_name)):
            return cache_values
        if cache_values.shape == req_shape:
            return cache_values
        if cache_values.ndim != len(req_shape):
            raise ValueError(
                f"Invalid cache tensor dims: got {cache_values.ndim}, expected {len(req_shape)}"
            )
        pad_width = []
        for cache_dim, req_dim in zip(cache_values.shape, req_shape):
            if cache_dim > req_dim:
                raise ValueError(
                    f"Unexpected dim for cache tensor: {cache_values.shape}, expected: {req_shape}"
                )
            before = 0
            after = req_dim - cache_dim
            pad_width.append((before, after))

        cache_padded = np.pad(
            cache_values, pad_width, mode="constant", constant_values=0
        )
        return cache_padded

    def _update_cache(self, new_values: list[np.ndarray], *, update_all: bool = False):
        cache_tensors = self._all_cache_names if update_all else self._dec_cache_names
        if (curr_len := len(cache_tensors)) != (new_len := len(new_values)):
            raise RuntimeError(
                f"Cache tensors mismatch: expected {curr_len} new values, got {new_len}"
            )
        for k, v in zip(cache_tensors, new_values):
            self._kv_cache[k] = self._pad_cache_tensor(k, v)

    def _get_decoder_token_input(
        self,
        input_tokens: list[int],
    ) -> dict[str, np.ndarray]:
        if isinstance(self._token_embeddings, np.ndarray):
            last_tok = input_tokens[-1]
            return {"token_embedding": np.expand_dims(self._token_embeddings[last_tok], axis=(0, 1))}
        return {"input_ids": np.array([input_tokens], dtype=np.int64)}

    def _run_decoder(
        self,
        input_tokens: list[int],
        *,
        seq_len: int,
    ) -> tuple[int, list[np.ndarray]]:
        decoder_inputs = self._get_decoder_token_input(input_tokens)
        decoder_inputs.update({
            **self._kv_cache,
            "current_len": np.array([[seq_len]], dtype=np.int64),
        })
        logits, *cache = self._decoder.infer(decoder_inputs)
        next_token = logits[0, -1].argmax().item()
        return next_token, cache

    def run(
        self,
        input: np.ndarray,
        max_tokens: int | None = None,
    ) -> np.ndarray:
        self._n_tokens_gen = 0
        max_tokens = (
            max_tokens
            if isinstance(max_tokens, int) and max_tokens < self._max_dec_len
            else self._max_dec_len
        )

        st = time.time()
        next_token = self._start_token_id
        tokens = [next_token]
        input = self._size_input(input)
        if self._preprocessor is not None:
            input = self._preprocessor.infer({"input_values": input})[0]
        encoder_input_name = "input_features" if self._preprocessor is not None else "input_values"
        encoder_out = self._encoder.infer({encoder_input_name: input})

        if self._gen_encoder_cache is not None:
            encoder_hidden_states = encoder_out[0].astype(np.float32)
            encoder_cache_outputs = self._gen_encoder_cache.infer(
                {"encoder_hidden_states": encoder_hidden_states}
            )
        else:
            encoder_cache_outputs = encoder_out

        enc_cache_names = [k for k in self._all_cache_names if "encoder" in k]
        for k, v in zip(enc_cache_names, encoder_cache_outputs):
            self._kv_cache[k] = v

        next_token, cache = self._run_decoder(tokens, seq_len=0)
        self._update_cache(cache)
        self._n_tokens_gen += 1
        tokens.append(next_token)

        for i in range(max_tokens):
            next_token, cache = self._run_decoder(
                [next_token], seq_len=i + 1
            )
            self._update_cache(cache)

            self._n_tokens_gen += 1
            tokens.append(next_token)
            if next_token == self._end_token_id:
                break

        self._infer_times.append(time.time() - st)
        return np.array([tokens])


def batch_prefill_sizes(model: InferenceRunner | str | os.PathLike) -> tuple[int, ...]:
    """Return symbolic chunk sizes from VMFB reflection, legacy config, or symbolic ONNX."""
    model_path = Path(model) if isinstance(model, (str, os.PathLike)) else Path(model.model_path)
    if not isinstance(model, (str, os.PathLike)):
        invoker = getattr(model, "_invoker", None)
        vm_function = getattr(invoker, "vm_function", None)
        reflection = getattr(vm_function, "reflection", None) or {}
        if "torq.batch_sizes" in reflection:
            sizes = reflection["torq.batch_sizes"]
            if isinstance(sizes, str):
                try:
                    sizes = [int(part) for part in sizes.split(",")]
                except ValueError as error:
                    raise ValueError(
                        "VMFB torq.batch_sizes must list the compiled sizes, including 1"
                    ) from error
            if (
                not isinstance(sizes, (list, tuple))
                or any(type(size) is not int or size < 1 for size in sizes)
                or len(set(sizes)) != len(sizes)
                or 1 not in sizes
            ):
                raise ValueError(
                    "VMFB torq.batch_sizes must list the compiled sizes, including 1"
                )
            return tuple(sorted(sizes))

    config_path = model_path.parent / "config.json"
    sizes = json.loads(config_path.read_text()).get("batch_prefill_sizes") if config_path.exists() else None
    if not sizes:
        if isinstance(model, ORTInferenceRunner):
            shapes = model.input_shapes
            if any(
                len(shape) > 1 and not isinstance(shape[1], int)
                for name, shape in shapes.items()
                if name in ("input_ids", "token_embedding", "inputs_embeds")
            ):
                return (1, 3, 8)
        return ()
    if not isinstance(sizes, list) or 1 not in sizes:
        raise ValueError(f"{config_path}: batch_prefill_sizes must list the compiled sizes, including 1")
    from ..model_export.prefill import canonical_sizes
    return canonical_sizes(sizes)


def find_single_data_file(
    model_path: str | os.PathLike,
    pattern: str,
    description: str,
) -> Path | None:
    paths = list(Path(model_path).parent.glob(pattern))
    if not paths:
        return None

    paths = list({p.resolve(): p for p in paths}.values())
    if len(paths) > 1:
        raise RuntimeError(
            f"Expected a single {description} file, found {len(paths)}: {paths}"
        )
    return paths[0]
