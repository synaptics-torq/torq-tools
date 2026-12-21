# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from torq.compiler.tools.binaries import find_tool

from torq.model_export.prefill_sizes import recommend


def test_probe_reads_compiler_tile_width(tmp_path):
    # Force weight tiling without depending on the compiler's choice of width.
    weights = np.random.default_rng(0).random((640, 1024), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "projection",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 640])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 1024])],
        [numpy_helper.from_array(weights, "w")],
    )
    path = tmp_path / "projection.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)

    report = recommend(path, "SL2610", ["--torq-convert-dtypes", "--torq-convert-io-dtype"],
                       tmp_path, cap=4, tool=find_tool())
    assert report and report.chosen == [4]
    for size in (1, 4):
        width = report.shapes[0].points[size].width
        assert width is not None and 0 < width < weights.shape[1]
