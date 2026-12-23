# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2025 Synaptics Incorporated.

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import numpy.typing as npt

class InferenceRunner(ABC):

    def __init__(
        self,
        model_path: str | os.PathLike,
    ):
        self._model_path: Path = Path(model_path)
        self._infer_time_ms: float = 0.0

    @property
    def model_path(self) -> str | os.PathLike:
        return self._model_path

    @property
    def infer_time_ms(self) -> float:
        return self._infer_time_ms

    @property
    def input_shapes(self) -> Mapping[str, Sequence[int | str | None]]:
        return {}

    @abstractmethod
    def _infer(self, inputs: Sequence[npt.NDArray] | Mapping[str, npt.NDArray]) -> Sequence[npt.NDArray]:
        ...

    def infer(self, inputs: Sequence[npt.NDArray] | Mapping[str, npt.NDArray]) -> Sequence[npt.NDArray]:
        st = perf_counter_ns()
        results = self._infer(inputs)
        self._infer_time_ms = (perf_counter_ns() - st) / 1e6
        return results


class ORTInferenceRunner(InferenceRunner):

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        n_threads: int | None = None
    ):
        super().__init__(model_path)

        if self._model_path.name.lower().endswith((".vmfb", ".vmfb.trim")):
            raise ValueError("Pass an ONNX model to torq-tools. Run compiled VMFBs with torq-examples.")

        self._opts = ort.SessionOptions()
        if isinstance(n_threads, int):
            self._opts.intra_op_num_threads = n_threads
            self._opts.inter_op_num_threads = n_threads
        self._sess = ort.InferenceSession(self._model_path, self._opts, providers=['CPUExecutionProvider'])

    @property
    def input_shapes(self) -> Mapping[str, Sequence[int | str | None]]:
        return {value.name: value.shape for value in self._sess.get_inputs()}

    def _infer(self, inputs: list[npt.NDArray] | dict[str, npt.NDArray]) -> list[npt.NDArray]:
        return [np.asarray(o) for o in self._sess.run(None, inputs)]
