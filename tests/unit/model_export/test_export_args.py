# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Defaults and opt-outs defined by the shared argument helpers."""

import argparse
from importlib import import_module
from types import SimpleNamespace

import pytest

from support.model_export import StubDecoderExporter
from torq.utils.onnx import add_decoder_args, add_onnx_args


def test_extract_embeddings_is_on_by_default():
    parser = argparse.ArgumentParser()
    add_onnx_args(parser, extract_embeddings=True)
    assert parser.parse_args([]).extract_embeddings is True
    assert parser.parse_args(["--no-extract-embeddings"]).extract_embeddings is False


def test_split_lm_head_on_and_batch_prefill_default():
    parser = argparse.ArgumentParser()
    add_decoder_args(parser, model_name="test", split_lm_head=True, batch_prefill=True)
    defaults = parser.parse_args([])
    assert defaults.split_lm_head is True
    assert defaults.batch_prefill is True
    off = parser.parse_args(["--no-split-lm-head", "--no-batch-prefill"])
    assert off.split_lm_head is False
    assert off.batch_prefill is False
    assert parser.parse_args(["--batch-prefill-sizes", "8,32"]).batch_prefill_sizes == (1, 8, 32)
    with pytest.raises(SystemExit):
        parser.parse_args(["--no-batch-prefill", "--batch-prefill-sizes", "8"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--batch-prefill", "8"])


def test_smollm2_context_default(monkeypatch):
    from torq.models.smollm2 import export

    parser = argparse.ArgumentParser()
    export.add_smollm2_export_args(parser)
    config = SimpleNamespace(num_attention_heads=9, hidden_size=576, vocab_size=49152)
    monkeypatch.setattr(export.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    assert parser.parse_args([]).context_length == 2048
    assert export.SmolLM2ModelExporter()._context_length == 2048


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], 256),
        (["-s", "qwen2.5-0.5b-instruct"], 2048),
        (["--hf-repo", "example/qwen2-finetune"], 2048),
        (["--context-length", "2048"], 2048),
        (["-s", "qwen2.5-0.5b-instruct", "-c", "256"], 256),
    ],
)
def test_qwen_export_context_follows_source_config(flags, expected, monkeypatch, capsys):
    from torq.models.qwen import export

    def load_config(repo, **kwargs):
        model_type = "qwen3" if repo == export.DEFAULT_HF_REPO else "qwen2"
        return export.AutoConfig.for_model(model_type)

    parser = argparse.ArgumentParser()
    export.add_qwen_export_args(parser)
    monkeypatch.setattr(export.AutoConfig, "from_pretrained", load_config)

    export.export_qwen_from_args(parser.parse_args(["--view-graph-edits", *flags]))
    assert f"PrecomputeRotaryTables:[{expected}]" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["gemma3", "qwen"])
def test_batch_prefill_preflight_precedes_gptq_download(model, tmp_path, monkeypatch):
    cli = import_module(f"torq.models.{model}.export")
    parser = argparse.ArgumentParser()
    getattr(cli, f"add_{model}_export_args")(parser)
    args = parser.parse_args(["--batch-prefill-sizes", "8"])
    exporter = StubDecoderExporter(tmp_path, {})
    monkeypatch.setattr(cli, f"{model.capitalize()}ModelExporter", lambda *args, **kwargs: exporter)

    def missing_compiler(*args):
        raise ValueError("compiler does not support --torq-batch-sizes")

    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", missing_compiler)
    monkeypatch.setattr(cli, "_resolve_gptq_checkpoint", lambda *args: pytest.fail("tried to download GPTQ weights"))
    with pytest.raises(ValueError, match="--torq-batch-sizes"):
        getattr(cli, f"export_{model}_from_args")(args)
