# Depth Anything V2 export for Torq

See the [model export guide](../README.md) for setup, common flags, compiler configuration and graph-edit controls.

Export pipeline for **Depth Anything V2 Small** (monocular relative depth): the dynamically quantized ONNX from Hugging Face becomes a static, NSS-only VMFB for the Torq board (no CSS, no host fallback).

## Source model

`onnx/model_int8.onnx` from [`onnx-community/depth-anything-v2-small`](https://huggingface.co/onnx-community/depth-anything-v2-small), downloaded on first run. It is quantized dynamically: every linear layer and convolution has int8 weights and quantizes its input to uint8 at run time (`DynamicQuantizeLinear`); the attention products, normalization, GELU, residual adds and the two transposed convolutions stay in float and run as bf16 on the NPU.

`--hf-repo` selects another repository with the same file layout; `--onnx-source-dir` uses a local copy (it needs `config.json` and `model_int8.onnx`, directly or under `onnx/`).

## Usage

```sh
torq-export-model depth-anything                      # 196x196, fastest variant
torq-export-model depth-anything -s 252 --variant fast
torq-export-model depth-anything --view-graph-edits   # print the edit plan

torq-infer-model depth-anything -m <variant dir>/model.onnx -s 196 photo.jpg          # host, onnxruntime
torq-infer-model depth-anything -m <variant dir>/compiled/model.vmfb -s 196 photo.jpg # board, NPU
```

| Flag | Meaning |
|---|---|
| `-s, --size` | Square input and output side, a multiple of the 14-pixel patch (default 196; native 518) |
| `--variant` | `fastest` (default), `fast` or `exact`, see below |

Output: `<models-dir>/<hf-repo>/export/int8/static_<size>[_<variant>]/` holds `model.onnx` (the exact graph Torq compiles, also the CPU reference), `depth_anything.json` (size and variant) and `compiled/model.vmfb`. The VMFB takes `pixel_values` `[1,3,S,S]` and returns `predicted_depth` `[1,S,S]`, both bf16; larger values are nearer. Preprocessing: resize to S x S, scale to 0..1, normalize with the ImageNet mean and standard deviation.

## Variants

| Variant | Change to the source graph | Board, 196x196 | Quality vs fp32 |
|---|---|---|---|
| `exact` | none | 267 ms | 0.986 |
| `fast` | GELU in its tanh form with one Sigmoid (`ReplaceErfGelu`); `Erf` costs about four Sigmoid passes on NSS | 224 ms | 0.991 |
| `fastest` | `fast` + the two output convolutions run before the final upsample instead of after it | 203 ms | 0.989 |

`fastest` at 252x252: 394 ms, quality 0.995 (8 images).

Latency is one inference on an SL2610 board. Quality is the Pearson correlation of the NPU output with the fp32 model at the same size over COCO images (32 images; 8 for `exact`). `fast` is visually identical to `exact`. `fastest` is not what the model was trained with: object edges come out slightly stair-stepped.

## Choosing the size

Agreement with the fp32 model at its native 518x518 (Pearson, 16 COCO images, int8 model in onnxruntime):

| Size | 126 | 154 | 182 | 196 | 224 | 252 | 518 |
|---|---|---|---|---|---|---|---|
| Agreement | 0.48 | 0.68 | 0.91 | 0.93 | 0.95 | 0.97 | 1.00 |

Below about 182 the model, fp32 included, is unreliable: some images come out with inverted depth.

Board latency, `exact` variant: 196: 267 ms, 252: 502 ms, 518: 4196 ms (onnxruntime on the board's two CPU cores, same ONNX: 877, 1646 and 10293 ms).

## Graph edits

All edits are registered graph edits, so the [graph-edit controls](../README.md#graph-edit-controls) apply.

| Edit | Why | Exact |
|---|---|---|
| `ConvIntegerToMatMulInteger` | Torq lowers `MatMulInteger` with a run-time zero point to NSS but not `ConvInteger` (31 nodes). The input is padded in float, quantized once, the kernel taps are sliced from the uint8 tensor and multiplied by the reshaped weights | yes, bit-identical |
| `ReplaceScalarGatherWithSlice` | the q/k/v split (`Gather` with a constant index) has no NSS kernel | yes |
| `ReplaceLinearResizeWithMatMul` | bilinear `align_corners` `Resize` has no NSS kernel; it becomes two constant `MatMul`s | to float rounding |
| `ReplaceErfGelu` (`fast`, `fastest`) | speed | no, max error about 5e-4 |

## Compiler

Validated with torq-compile 2.3.0 plus the `DynamicQuantizeLinear` reciprocal fix ("keep the reciprocal mantissa LUT out of the sign bit"); stock 2.3.0 was not validated for this model. Pass the patched binary with `--use-binary --compiler-path`.

`compile_flags.json` holds the flag set; the exporter adds `--torq-prefetch-algorithm=stream-schedule` up to 280x280. Larger inputs tile into far more NSS programs (about 143,000 at 518x518), where the stream-schedule pass takes over an hour and then fails, so they compile with `--torq-prefetch-algorithm=none --torq-max-nss-programs-size=33554432`.
