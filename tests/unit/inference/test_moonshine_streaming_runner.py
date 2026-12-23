# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Synaptics Incorporated.

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from torq.models.moonshine_streaming._inference import MoonshineStreaming


@pytest.mark.parametrize(
    ("samples", "valid_frames", "expected_chunks"),
    [
        (0, 0, []),
        (3, 2, [[1, 1, 1, 0], [0, 0, 0, 0]]),
        (12, 3, [[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]]),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_streaming_flushes_final_audio_within_memory_capacity(samples, valid_frames, expected_chunks, packed):
    runner = MoonshineStreaming.__new__(MoonshineStreaming)
    runner._chunk_len = 4
    runner._feature_stride = 2
    runner._warmup_chunks = 1
    runner._total_lookahead = 2
    runner._hidden_size = runner._c1_channels = 1
    runner._n_enc_layers = 0
    runner._enc_left_ctx = []
    runner._pos_emb = np.zeros((4, 1), dtype=np.float32)
    runner._enc_dtype = runner._dec_dtype = np.float32
    runner._n_layers = runner._n_kv_heads = runner._head_dim = runner._max_tokens = 1
    runner._max_memory_len = 3
    runner._start_token_id, runner._end_token_id = 1, 2
    runner._extract_embeddings = False
    runner._packed_cross_kv = packed
    runner._infer_times = []
    keys = np.ones((1, 1, 1, 2, 1), dtype=np.float32)
    runner._encoder = SimpleNamespace(infer=Mock(return_value=(keys, keys * 2, None, None, None)))
    runner._decoder = SimpleNamespace(infer=Mock(return_value=(np.array([[[0, 0, 1]]]), 0, 0)))

    runner.run(np.ones((1, samples), dtype=np.float32), max_tokens=1)

    chunks = [call.args[0]["audio_chunk"][0].tolist() for call in runner._encoder.infer.call_args_list]
    assert chunks == expected_chunks
    feed = runner._decoder.infer.call_args.args[0]
    valid = np.arange(3) < valid_frames
    np.testing.assert_array_equal(feed["cross_attn_bias"].ravel(), np.where(valid, 0, -1e9))
    if packed:
        np.testing.assert_array_equal(feed["cross_kv"].reshape(2, 3), [valid, valid * 2])
    else:
        np.testing.assert_array_equal(feed["k_cross_0"].ravel(), valid)
        np.testing.assert_array_equal(feed["v_cross_0"].ravel(), valid * 2)
