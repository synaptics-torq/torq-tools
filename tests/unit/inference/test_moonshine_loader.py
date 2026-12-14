# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Synaptics Incorporated.

import pytest

from torq.models.moonshine import _inference as moonshine


def _touch(path):
    path.write_bytes(b"")
    return path


def test_load_moonshine_dispatches_dynamic_onnx(tmp_path, monkeypatch):
    encoder = _touch(tmp_path / "encoder.onnx")
    decoder = _touch(tmp_path / "decoder_merged.onnx")
    called = {}

    def fake_from_onnx(*args, **kwargs):
        called["args"] = args
        called["kwargs"] = kwargs
        return "dynamic"

    monkeypatch.setattr(moonshine.MoonshineDynamic, "from_onnx", staticmethod(fake_from_onnx))

    result = moonshine.load_moonshine(tmp_path, "tiny", None, n_threads=2)

    assert result == "dynamic"
    assert called["args"] == (encoder, decoder, "tiny", None)
    assert called["kwargs"] == {"n_threads": 2}


def test_load_moonshine_dispatches_static_onnx(tmp_path, monkeypatch):
    encoder = _touch(tmp_path / "encoder.onnx")
    gen_encoder_cache = _touch(tmp_path / "gen_encoder_cache.onnx")
    decoder = _touch(tmp_path / "decoder.onnx")
    called = {}

    def fake_loader(*args, **kwargs):
        called["args"] = args
        called["kwargs"] = kwargs
        return "static"

    monkeypatch.setattr(moonshine.MoonshineStatic, "from_onnx", staticmethod(fake_loader))

    result = moonshine.load_moonshine(tmp_path, "base", None, n_threads=3)

    assert result == "static"
    assert called["args"] == (encoder, gen_encoder_cache, decoder, "base")
    assert called["kwargs"] == {"n_threads": 3}


@pytest.mark.parametrize("extension", ["tflite", "vmfb"])
def test_find_models_only_selects_onnx(tmp_path, extension):
    _touch(tmp_path / f"encoder.{extension}")
    _touch(tmp_path / f"decoder.{extension}")

    with pytest.raises(FileNotFoundError, match="No ONNX model files"):
        moonshine.find_models(tmp_path)

    encoder = _touch(tmp_path / "encoder.onnx")
    assert moonshine.find_models(tmp_path) == [encoder]
