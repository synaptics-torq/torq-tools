# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Full-integer TFLite quantization with narrowed SiLU ranges.

The depth head ends in a smooth one-channel map, so quantization noise of the last layers shows up as bands. Most of
that noise is avoidable: MinMax calibration spreads the 256 input codes of a SiLU over its whole input range, such as
[-23, 18], although every input below about -4 gives nearly the same output and the maximum is set by a few pixels of
one image. Narrowing these ranges between calibration and quantization saturates the rest. The graph and its run time
do not change.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

# SiLU(-4) = -0.07; the minimum of SiLU is -0.2785, at -1.28.
SILU_INPUT_MIN = -4.0
SILU_OUTPUT_MIN = -0.2785
# Running the calibrated float model keeps every intermediate tensor, so limit the images for the maxima.
N_RANGE_IMAGES = 64


def calibrate(saved_model: Path, samples: Callable[[], Iterable[np.ndarray]]) -> bytes:
    """Float TFLite model with the MinMax range of every tensor."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([x] for x in samples())
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter._experimental_calibrate_only = True
    return bytes(converter.convert())


def find_silus(model) -> list[tuple[int, int]]:
    """``(input, output)`` tensor indices of each ``x * LOGISTIC(x)`` in a TFLite model object."""
    from tensorflow.lite.tools import flatbuffer_utils

    operators = model.subgraphs[0].operators
    names = [flatbuffer_utils.opcode_to_name(model, op.opcodeIndex) for op in operators]
    sigmoid_input = {op.outputs[0]: op.inputs[0] for op, name in zip(operators, names) if name == "LOGISTIC"}
    silus = []
    for op, name in zip(operators, names):
        if name != "MUL":
            continue
        for x, gate in (tuple(op.inputs), tuple(op.inputs)[::-1]):
            if sigmoid_input.get(gate) == x:
                silus.append((int(x), int(op.outputs[0])))
    return silus


def mean_image_maxima(calibrated: bytes, tensors: list[int], samples: Iterable[np.ndarray]) -> dict[int, float]:
    """For each tensor, its maximum on each sample, averaged over the samples."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_content=calibrated, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    maxima = defaultdict(list)
    for x in samples:
        interpreter.set_tensor(input_index, x)
        interpreter.invoke()
        for tensor in tensors:
            maxima[tensor].append(float(interpreter.get_tensor(tensor).max()))
    return {tensor: float(np.mean(values)) for tensor, values in maxima.items()}


def narrow_silu_ranges(calibrated: bytes, samples: Iterable[np.ndarray]) -> tuple[bytes, int]:
    """Return the model with narrowed SiLU input and output ranges, and the number of SiLUs."""
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.convert_bytearray_to_object(bytearray(calibrated))
    silus = find_silus(model)
    maxima = mean_image_maxima(calibrated, [x for x, _ in silus], samples)
    tensors = model.subgraphs[0].tensors
    for x, y in silus:
        for tensor, lower in ((x, SILU_INPUT_MIN), (y, SILU_OUTPUT_MIN)):
            ranges = tensors[tensor].quantization
            ranges.min, ranges.max = [max(float(ranges.min[0]), lower)], [maxima[x]]
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model)), len(silus)


def quantize_int8(calibrated: bytes) -> bytes:
    """Calibrated float TFLite model -> int8 model with int8 input and output."""
    import tensorflow as tf
    from tensorflow.lite.python.convert import mlir_quantize

    return bytes(mlir_quantize(calibrated, input_data_type=tf.int8, output_data_type=tf.int8))
