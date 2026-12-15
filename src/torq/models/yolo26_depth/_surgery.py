# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Graph changes between the Ultralytics ONNX export and the int8 model. Both keep the output exact."""

import numpy as np
import onnx_graphsurgeon as gs


def cut_at_log_depth(graph: gs.Graph, output_name: str = "log_depth"):
    """End the model at the output of the last convolution, ``[1, 1, S/4, S/4]`` log depth.

    The rest of the exported tail, ``Clip -> Exp -> Pow/Mul (calibration) -> 4x Resize``, only rescales the values and
    interpolates them. It runs on the host from a 256-entry table; quantizing ``Exp`` would waste most of the int8
    range on far pixels.
    """
    clips = [node for node in graph.nodes if node.op == "Clip"]
    if len(clips) != 1 or not any(node.op == "Exp" for node in graph.nodes):
        raise ValueError("Not a YOLO26 depth model: expected one 'Clip -> Exp' tail")
    out = clips[0].inputs[0]
    if not out.inputs or out.inputs[0].op != "Conv":
        raise ValueError("Expected the depth tail to start at a convolution")
    out.name, out.dtype = output_name, np.float32
    graph.outputs = [out]
    graph.cleanup(remove_unused_graph_inputs=True).toposort()


def align_corners_matrix(n_in: int, n_out: int) -> np.ndarray:
    """``[n_out, n_in]`` weights of a linear resize with ``align_corners``."""
    weights = np.zeros((n_out, n_in), np.float32)
    for i in range(n_out):
        pos = i * (n_in - 1) / (n_out - 1)
        lo = min(int(pos), n_in - 2)
        weights[i, lo], weights[i, lo + 1] = 1 - (pos - lo), pos - lo
    return weights


def replace_align_corners_resize(graph: gs.Graph) -> int:
    """Bilinear ``align_corners`` Resize -> one constant MatMul per axis; the NPU has no kernel for the Resize."""
    count = 0
    for node in [n for n in graph.nodes if n.op == "Resize" and n.attrs.get("mode") == "linear"]:
        if node.attrs.get("coordinate_transformation_mode") != "align_corners":
            raise ValueError(f"Unsupported Resize '{node.name}': {node.attrs}")
        x, y = node.inputs[0], node.outputs[0]
        (_, c, h, w), (_, _, h_out, w_out) = x.shape, y.shape
        name = f"upsample{count}"

        def var(suffix: str, shape: list[int]) -> gs.Variable:
            return gs.Variable(f"{name}_{suffix}", np.float32, shape)

        wide, turned, tall = var("w", [1, c, h, w_out]), var("t", [1, c, w_out, h]), var("h", [1, c, w_out, h_out])
        weights_w = gs.Constant(f"{name}_weights_w", align_corners_matrix(w, w_out).T)
        weights_h = gs.Constant(f"{name}_weights_h", align_corners_matrix(h, h_out).T)
        node.outputs = []
        graph.nodes += [
            gs.Node("MatMul", f"{name}/matmul_w", inputs=[x, weights_w], outputs=[wide]),
            gs.Node("Transpose", f"{name}/to_columns", {"perm": [0, 1, 3, 2]}, [wide], [turned]),
            gs.Node("MatMul", f"{name}/matmul_h", inputs=[turned, weights_h], outputs=[tall]),
            gs.Node("Transpose", f"{name}/to_rows", {"perm": [0, 1, 3, 2]}, [tall], [y]),
        ]
        count += 1
    graph.cleanup().toposort()
    return count
