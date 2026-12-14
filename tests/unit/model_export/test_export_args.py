# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Defaults and opt-outs defined by the shared argument helpers."""

import argparse
from importlib import import_module

import pytest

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
    assert defaults.batch_prefill is None
    off = parser.parse_args(["--no-split-lm-head", "--no-batch-prefill"])
    assert off.split_lm_head is False
    assert off.batch_prefill is False


@pytest.mark.parametrize("model", ["gemma3", "qwen"])
def test_batch_prefill_preflight_precedes_gptq_download(model, monkeypatch):
    cli = import_module(f"torq.models.{model}.export")
    parser = argparse.ArgumentParser()
    getattr(cli, f"add_{model}_export_args")(parser)
    args = parser.parse_args(["--batch-prefill"])
    exporter = argparse.Namespace(_static_models=True, _max_gen_tokens=256)
    monkeypatch.setattr(cli, f"{model.capitalize()}ModelExporter", lambda *args, **kwargs: exporter)

    def missing_compiler(*args):
        raise ValueError("compiler does not support --torq-batch-sizes")

    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", missing_compiler)
    monkeypatch.setattr(cli, "_resolve_gptq_checkpoint", lambda *args: pytest.fail("tried to download GPTQ weights"))
    with pytest.raises(ValueError, match="--torq-batch-sizes"):
        getattr(cli, f"export_{model}_from_args")(args)
