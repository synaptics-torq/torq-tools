# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Synaptics Incorporated.

from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from torq.inference.transformers import (
    batch_prefill_sizes,
    DecoderOnlyConfig,
    DynamicDecoderOnlyRunner,
    StaticDecoderOnlyRunner,
)
from torq.models.gemma3._inference import Gemma3Dynamic
from torq.models.liquid._inference import LiquidStatic
from torq.models.smollm2._inference import SmolLM2Dynamic


class _Encoded:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _FakeTokenizer:
    def encode(self, text: str) -> _Encoded:
        if text == "\n":
            return _Encoded([10])
        if text == "\n\n":
            return _Encoded([11])
        return _Encoded([ord(c) % 50 for c in text] or [0])

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return ",".join(str(i) for i in ids)

    def token_to_id(self, token: str) -> int | None:
        if token == "<end_of_turn>":
            return 99
        return None


class _FakeRunner:
    input_shapes = {}

    def __init__(self, tokens: list[int] | None = None):
        self.model_path = Path("model.onnx")
        self.tokens = tokens or [3]
        self.calls = []

    def infer(self, inputs):
        self.calls.append(inputs)
        token = self.tokens[min(len(self.calls) - 1, len(self.tokens) - 1)]
        logits = np.zeros((1, 1, max(token + 1, 4)), dtype=np.float32)
        logits[0, 0, token] = 1.0
        cache = [
            np.asarray(v).copy()
            for k, v in inputs.items()
            if k.startswith("past_key_values.")
        ]
        return [logits, *cache]


_CONFIG = DecoderOnlyConfig(
    n_layers=2,
    n_kv_heads=3,
    head_dim=5,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
)


class _DemoMixin:
    def _init_model_metadata(self):
        self._nl_token_id = 10

    def _tokenize_input(self, input: str, role: str | None = None) -> list[int]:
        return [int(c) for c in input] if input else []

    def _stop_decoding(self, next_token: int, gen_tokens: list[int]) -> bool:
        return next_token == self._eos_token_id


class _DemoDynamic(_DemoMixin, DynamicDecoderOnlyRunner):
    def __init__(self, model: _FakeRunner, *, include_position_ids: bool):
        DynamicDecoderOnlyRunner.__init__(
            self,
            model,
            _CONFIG,
            max_prompt_tokens=4,
            max_new_tokens=3,
            tokenizer=_FakeTokenizer(),
            sys_prompt=None,
            include_position_ids=include_position_ids,
        )


class _FakeLMHead:
    """Standalone split LM head: hidden states in, logits out."""

    def __init__(self, token: int, vocab_size: int = 8):
        self.model_path = Path("lm_head.onnx")
        self.calls = []
        self.token = token
        self.vocab_size = vocab_size

    def infer(self, inputs):
        self.calls.append(inputs)
        logits = np.zeros((1, 1, self.vocab_size), dtype=np.float32)
        logits[0, 0, self.token] = 1.0
        return [logits]


class _DemoStatic(_DemoMixin, StaticDecoderOnlyRunner):
    def __init__(
        self,
        model: _FakeRunner,
        *,
        combined_kv_io: bool = True,
        token_embeddings: np.ndarray | None = None,
        token_id_lut: np.ndarray | None = None,
        lm_head: _FakeLMHead | None = None,
        prefill_model: _FakeRunner | None = None,
        prefill_size: int | None = None,
    ):
        StaticDecoderOnlyRunner.__init__(
            self,
            model,
            _CONFIG,
            max_prompt_tokens=4,
            context_length=7,
            tokenizer=_FakeTokenizer(),
            sys_prompt=None,
            combined_kv_io=combined_kv_io,
            token_embeddings=token_embeddings,
            token_id_lut=token_id_lut,
            lm_head=lm_head,
            prefill_model=prefill_model,
            prefill_size=prefill_size,
        )


def test_dynamic_runner_can_omit_or_include_position_ids():
    no_pos_model = _FakeRunner()
    no_pos = _DemoDynamic(no_pos_model, include_position_ids=False)
    no_pos._llm_step(5, 2)

    with_pos_model = _FakeRunner()
    with_pos = _DemoDynamic(with_pos_model, include_position_ids=True)
    with_pos._llm_step(5, 2)

    assert "position_ids" not in no_pos_model.calls[0]
    assert np.array_equal(with_pos_model.calls[0]["position_ids"], np.array([[2]], dtype=np.int64))


def test_decoder_only_prompt_tokens_are_capped_not_padded():
    """E-11: max_inp_len is a cap. Right-padding with pad_token_id would be
    attended over (static exports bake the causal mask in; the dynamic feed
    uses all-ones masks), degenerating short prompts to an immediate EOT."""
    dynamic = _DemoDynamic(_FakeRunner(), include_position_ids=True)
    static = _DemoStatic(_FakeRunner())

    for runner in (dynamic, static):
        assert runner._format_input_tokens([1, 2]) == [1, 2]
        assert runner._format_input_tokens([1, 2, 3, 4, 5]) == [1, 2, 3, 4]


def test_static_runner_builds_combined_and_separate_cache_shapes():
    combined = _DemoStatic(_FakeRunner(), combined_kv_io=True)
    separate = _DemoStatic(_FakeRunner(), combined_kv_io=False)

    assert list(combined._kv_cache) == [
        "past_key_values.0.key_value",
        "past_key_values.1.key_value",
    ]
    assert combined._kv_cache["past_key_values.0.key_value"].shape == (1, 7, 6, 5)
    assert len(separate._kv_cache) == 4
    assert separate._kv_cache["past_key_values.0.key"].shape == (1, 3, 7, 5)

    for runner in (combined, separate):
        assert runner.run("12", token_limit=3) == "3,3"
        assert {name: value.shape for name, value in runner._init_cache().items()} == {
            name: value.shape for name, value in runner._kv_cache.items()
        }
        assert runner.run("12") == "3,3,3,3,3,3"


def test_dynamic_token_limit_only_applies_to_one_run():
    runner = _DemoDynamic(_FakeRunner(), include_position_ids=True)
    assert runner.run("12", token_limit=1) == "3"
    assert runner.run("12") == "3,3,3"


class _RowsRunner(_FakeRunner):
    """Read-only KV cache graph: outputs one new time-major row per cache, filled with the position."""

    def infer(self, inputs):
        logits, *cache = super().infer(inputs)
        pos = inputs["position_ids"].item()
        return [logits, *(np.full(c[:, :1].shape, pos + 1, np.float32) for c in cache)]


class _HiddenStateRunner(_FakeRunner):
    def infer(self, inputs):
        _, *cache = super().infer(inputs)
        count = inputs["input_ids"].shape[1]
        hidden = np.zeros((1, count, 5), np.float32)
        hidden[0, -1, 0] = count
        return [hidden, *cache]


def test_static_runner_writes_read_only_cache_rows_at_their_position():
    runner = _DemoStatic(_RowsRunner(tokens=[3, 3, 2]))
    runner.run("12")
    rows = runner._kv_cache["past_key_values.1.key_value"][0, :, 0, 0]
    np.testing.assert_array_equal(rows, [1, 2, 3, 0, 0, 0, 0])

    # A new run starts from a clean cache, not the rows written by the last one.
    runner.run("1")
    rows = runner._kv_cache["past_key_values.1.key_value"][0, :, 0, 0]
    np.testing.assert_array_equal(rows, [1, 0, 0, 0, 0, 0, 0])

def test_static_runner_uses_token_embeddings_and_token_lut():
    model = _FakeRunner(tokens=[1])
    embeddings = np.arange(30, dtype=np.float32).reshape(10, 3)
    runner = _DemoStatic(
        model,
        token_embeddings=embeddings,
        token_id_lut=np.array([8, 42], dtype=np.int64),
    )

    next_token, _ = runner._llm_step(2, 0)

    assert next_token == 42
    assert model.calls[0]["token_embedding"].shape == (1, 1, 3)
    assert np.array_equal(model.calls[0]["token_embedding"][0, 0], embeddings[2])


def test_static_runner_chains_split_lm_head():
    """With a split LM head the model's first output is hidden states."""
    # Without the head, sampling the model output directly yields token 1.
    unified = _DemoStatic(_FakeRunner(tokens=[1]))
    assert unified._llm_step(2, 0)[0] == 1

    model = _FakeRunner(tokens=[1])
    lm_head = _FakeLMHead(token=6)
    runner = _DemoStatic(model, lm_head=lm_head)

    next_token, _ = runner._llm_step(2, 0)

    # Sampled from the head's logits, not the model's hidden states.
    assert next_token == 6
    # The model's first output is forwarded to the head verbatim.
    hidden_states = lm_head.calls[0]["last_hidden_states"]
    assert hidden_states.shape == (1, 1, 4)
    assert int(hidden_states[0, -1].argmax()) == 1


def test_static_runner_split_lm_head_remaps_through_token_lut():
    model = _FakeRunner(tokens=[1])
    lm_head = _FakeLMHead(token=1)
    runner = _DemoStatic(
        model,
        lm_head=lm_head,
        token_id_lut=np.array([8, 42], dtype=np.int64),
    )

    next_token, _ = runner._llm_step(2, 0)

    assert next_token == 42


def test_static_runner_uses_prefill_model_for_full_chunks_then_decode_for_remainder():
    decode_model = _FakeRunner(tokens=[1])
    prefill_model = _FakeRunner(tokens=[2])
    lm_head = _FakeLMHead(token=6)
    runner = _DemoStatic(
        decode_model,
        lm_head=lm_head,
        prefill_model=prefill_model,
        prefill_size=2,
    )

    next_token, curr_seq_len = runner._prefill_prompt([3, 4, 5], start_seq_len=1)

    assert next_token == 6
    assert curr_seq_len == 4
    assert np.array_equal(prefill_model.calls[0]["input_ids"], np.array([[3, 4]]))
    assert np.array_equal(prefill_model.calls[0]["position_ids"], np.array([[1]]))
    assert np.array_equal(decode_model.calls[0]["input_ids"], np.array([[5]]))
    assert np.array_equal(decode_model.calls[0]["position_ids"], np.array([[3]]))
    assert len(lm_head.calls) == 2


def test_gemma3_stop_rules_are_preserved():
    runner = Gemma3Dynamic.__new__(Gemma3Dynamic)
    runner._eos_token_id = 2
    runner._end_of_turn_id = 99
    runner._instruct_model = False
    runner._double_nl_token_id = 11
    runner._nl_token_id = 10

    assert runner._stop_decoding(2, [2])
    assert runner._stop_decoding(99, [99])
    assert runner._stop_decoding(11, [1, 2, 11])
    assert runner._stop_decoding(7, [1, 10, 10])
    assert not runner._stop_decoding(7, [1, 2, 7])


def test_decoder_can_preserve_function_call_markers():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "<start_function_call>": 3}, unk_token="<unk>"))
    tokenizer.add_special_tokens(["<start_function_call>"])
    runner = _DemoDynamic(_FakeRunner([3]), include_position_ids=False)
    runner._tokenizer = tokenizer

    assert runner.run("1") == ""
    assert "<start_function_call>" in runner.run("1", skip_special_tokens=False)


def test_all_configured_stop_tokens_are_honored(monkeypatch):
    monkeypatch.setattr(f"{__name__}._CONFIG", replace(_CONFIG, eos_token_id=[2, 3]))
    for runner in (
        _DemoDynamic(_FakeRunner([3]), include_position_ids=False),
        _DemoStatic(_FakeRunner([3])),
    ):
        assert runner._eos_token_id == 2
        assert runner.run("1") == "3"
        assert runner._n_tokens_gen == 1


def test_smollm2_stop_rules_are_preserved():
    runner = SmolLM2Dynamic.__new__(SmolLM2Dynamic)
    runner._eos_token_id = 2
    runner._instruct_model = False
    runner._nl_token_id = 10

    assert runner._stop_decoding(2, [2])
    assert runner._stop_decoding(7, [1, 10, 10])
    assert not runner._stop_decoding(7, [1, 2, 7])

    runner._instruct_model = True
    assert runner._stop_decoding(7, [7]) is None


def test_symbolic_prefill_chunks_one_model_and_checks_context(monkeypatch):
    class ReadOnlyRunner(_FakeRunner):
        def infer(self, inputs):
            logits, *_ = super().infer(inputs)
            ids = inputs["input_ids"]
            rows = np.broadcast_to(ids[:, :, None, None], (1, ids.shape[1], 6, 5)).copy()
            return [logits, rows, rows.copy()]

    model = ReadOnlyRunner()
    monkeypatch.setattr("torq.inference.transformers.batch_prefill_sizes", lambda model: (1, 3))
    runner = _DemoStatic(model)
    sampled = []
    runner.sample_next_token = lambda logits: sampled.append(logits) or 0
    _, position = runner._prefill_prompt(list(range(1, 8)))
    assert position == 7
    assert len(sampled) == 1  # only the final chunk is sampled
    assert [call["input_ids"].shape[1] for call in model.calls] == [3, 3, 1]
    assert [int(call["position_ids"][0, 0]) for call in model.calls] == [0, 3, 6]
    for cache in runner._kv_cache.values():
        np.testing.assert_array_equal(cache[0, :, 0, 0], range(1, 8))
    with pytest.raises(ValueError, match="context capacity"):
        runner._prefill_prompt([1, 2], start_seq_len=6)
    with pytest.raises(ValueError, match="context capacity"):
        runner._llm_step(1, 7)
    assert len(model.calls) == 3
    # A per-call generation limit does not shrink the context.
    runner._run([1, 2, 3, 4], token_limit=2)
    runner._prefill_prompt(list(range(1, 8)))
    with pytest.raises(ValueError, match="companion"):
        _DemoStatic(model, prefill_model=_FakeRunner(), prefill_size=3)


def test_symbolic_split_head_receives_only_final_hidden_row(monkeypatch):
    model = _HiddenStateRunner()
    monkeypatch.setattr("torq.inference.transformers.batch_prefill_sizes", lambda model: (1, 2))
    head = _FakeLMHead(3)
    runner = _DemoStatic(model, lm_head=head)
    sampled = []
    runner.sample_next_token = lambda logits: sampled.append(logits) or 0

    _, position = runner._prefill_prompt([1, 2, 3, 4])

    assert position == 4
    assert [call["input_ids"].shape[1] for call in model.calls] == [2, 2]
    assert len(head.calls) == 1
    hidden = head.calls[0]["last_hidden_states"]
    assert hidden.shape == (1, 1, 5)
    assert hidden[0, 0, 0] == 2
    assert len(sampled) == 1


def test_liquid_symbolic_split_head_skips_intermediate_sampling():
    model = _HiddenStateRunner()
    head = _FakeLMHead(3)
    runner = LiquidStatic.__new__(LiquidStatic)
    runner._model = model
    runner._token_embeddings = None
    runner._token_id_lut = None
    runner._lm_head = head
    runner._hidden_states_name = "last_hidden_states"
    runner._kv_cache = {"past_key_values.0.key_value": np.zeros((1, 7, 3, 5), np.float32)}
    runner._kv_cache_len = 7
    runner._input_names = set()
    runner._batch_prefill_sizes = (1, 2)
    runner._context_length = 7
    sampled = []
    runner.sample_next_token = lambda logits: sampled.append(logits) or 0

    _, position = runner._prefill_prompt([1, 2, 3, 4])

    assert position == 4
    assert [call["input_ids"].shape[1] for call in model.calls] == [2, 2]
    assert len(head.calls) == 1
    hidden = head.calls[0]["last_hidden_states"]
    assert hidden.shape == (1, 1, 5)
    assert hidden[0, 0, 0] == 2
    assert len(sampled) == 1


@pytest.mark.parametrize("count, expected", [(3, [2, 3, 1]), (5, [5, 3, 4])])
def test_static_runner_wraps_each_ring_independently(count, expected):
    runner = _DemoStatic(_FakeRunner())
    runner._ring_caches = frozenset({"ring"})
    runner._kv_cache = {
        "ring": np.zeros((1, 3, 6, 5), np.float32),
        "global": np.zeros((1, 7, 6, 5), np.float32),
        # A full conv state (LFM2) that is shorter than the context on the rows axis.
        "conv": np.zeros((1, 4, 3), np.float32),
    }
    values = np.arange(count, dtype=np.float32).reshape(1, count, 1, 1) + 1
    rows = np.broadcast_to(values, (1, count, 6, 5)).copy()
    conv = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    if count > 3:
        # Static companions were not built to mask a window inside a chunk.
        with pytest.raises(ValueError, match="capacity"):
            runner._update_cache([rows, rows, conv], 2)
        runner._batch_prefill_sizes = (1, count)
    runner._update_cache([rows, rows, conv], 2)
    np.testing.assert_array_equal(runner._kv_cache["ring"][0, :, 0, 0], expected)
    np.testing.assert_array_equal(runner._kv_cache["global"][0, 2:2+count, 0, 0], range(1, count+1))
    np.testing.assert_array_equal(runner._kv_cache["conv"], conv)


def test_symbolic_onnx_uses_validation_sizes_without_config(tmp_path):
    import onnx
    from torq.inference.runners import ORTInferenceRunner

    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["input_ids"], ["output"])],
        "main",
        [onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT64, [1, "sequence_length"])],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.INT64, [1, "sequence_length"])],
    )
    path = tmp_path / "transformer.onnx"
    onnx.save(onnx.helper.make_model(graph), path)
    assert batch_prefill_sizes(ORTInferenceRunner(path)) == (1, 3, 8)


@pytest.mark.parametrize("name", ["transformer.vmfb", "lm_head.vmfb.trim"])
def test_ort_runner_rejects_compiled_models(tmp_path, name):
    from torq.inference.runners import ORTInferenceRunner

    with pytest.raises(ValueError, match="Run compiled VMFBs with torq-examples"):
        ORTInferenceRunner(tmp_path / name)


@pytest.mark.parametrize(
    "dynamic, limit_flag",
    [
        (False, "--context-length"),
        (True, "--max-new-tokens"),
    ],
)
def test_qwen_cli_loads_onnx(dynamic, limit_flag, monkeypatch, capsys):
    import argparse

    from torq.models.qwen.infer import QwenDynamic, QwenStatic, add_qwen_infer_args, infer_qwen

    class Runner:
        def run(self, prompt, token_limit):
            assert token_limit == 32
            return prompt

    def load(model_path, *, max_inp_len, n_threads, **limits):
        assert (model_path, max_inp_len, n_threads) == ("model.onnx", None, 2)
        assert limits == {"max_new_tokens" if dynamic else "context_length": 32}
        return Runner()

    model_cls = QwenDynamic if dynamic else QwenStatic
    monkeypatch.setattr(model_cls, "from_onnx", staticmethod(load))
    parser = argparse.ArgumentParser()
    add_qwen_infer_args(parser)
    args = ["-m", "model.onnx", limit_flag, "32", "-j", "2", "Hello"]
    if dynamic:
        args.append("--dynamic-model")

    infer_qwen(parser.parse_args(args))

    assert capsys.readouterr().out == "Hello\n"


@pytest.mark.parametrize(
    "flags, error",
    [
        ([], "positive --context-length"),
        (["--max-new-tokens", "32"], "--max-new-tokens requires --dynamic-model"),
        (["--dynamic-model", "--context-length", "32"], "--context-length requires a static model"),
    ],
)
def test_qwen_cli_rejects_token_limits_for_the_wrong_mode(flags, error):
    import argparse

    from torq.models.qwen.infer import add_qwen_infer_args, infer_qwen

    parser = argparse.ArgumentParser()
    add_qwen_infer_args(parser)
    args = parser.parse_args(["-m", "model.onnx", *flags, "Hello"])

    with pytest.raises(ValueError, match=error):
        infer_qwen(args)
