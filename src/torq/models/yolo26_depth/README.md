# YOLO26 depth export for Torq

See the [model export guide](../README.md) for setup and common flags.

Export pipeline for **YOLO26-depth** (Ultralytics), nano, small and large: monocular depth in meters from one RGB image, as a static int8 model that runs entirely on the NPU (no CSS, no host fallback).

| `--model-size` | Input | Depth map | NPU (SL2610) | CPU, 2 cores, same int8 model | Agreement with fp32 |
|---|---|---|---|---|---|
| `n` (default) | 448x448 | 112x112 | 42.9 ms | 219 ms | 0.993 log-depth correlation, 99.8% of pixels within 25% |
| `s` | 448x448 | 112x112 | 65.0 ms | 335 ms | 0.995 log-depth correlation, 99.8% of pixels within 25% |
| `l` | 448x448 | 112x112 | 187 ms | 928 ms | 0.993 log-depth correlation, 99.9% of pixels within 25% |

Agreement is measured on 32 COCO images that were not used for calibration. It is not ground-truth accuracy.

## Usage

The export needs `ultralytics` (8.4.104 or newer), `onnx2tf` 1.28, `tensorflow` 2.19 and `tosa-converter-for-tflite` (on `PATH`). Install them in a separate environment: they do not support the NumPy version of torq-tools.

```sh
torq-export-model yolo26-depth                     # nano, 448x448
torq-export-model yolo26-depth --model-size s      # small; l: large
torq-export-model yolo26-depth -s 320 --skip-torq  # stop after the int8 TFLite
torq-export-model yolo26-depth --calib-dir photos  # calibrate on your own images

torq-infer-model yolo26-depth -m <export dir>/yolo26n_depth_448.tflite photo.jpg   # host
torq-infer-model yolo26-depth -m <export dir>/yolo26n_depth_448.vmfb photo.jpg     # board
```

Output goes to `<models-dir>/Ultralytics/yolo26<size>-depth/export/int8/static_<size>/`. Keep the `.json` file next to the model: it holds the quantization parameters and the depth calibration.

**Compiler:** needs torq-compiler main with PR #3519 (one-output-channel convolution) and the matching runtime; PR #3520 makes the nano model 6% faster. Releases up to 2.3.1 do not compile this model. Leave slicing on: on one slice the nano model takes 59 ms.

## Model interface

- Input: `[1, S, S, 3]` int8 RGB. Stretch the image to a square, without padding, as in training.
- Output: `[1, S/4, S/4, 1]` int8 log depth. `Yolo26Depth` turns it into meters with a 256-entry table: dequantize, clip to [-4, 5], `exp(a * x + b)`. Resize the map to the image as needed.

## What the export changes

1. **Cut at the log depth.** The source model ends with `Exp`, the calibration and a 4x bilinear resize. They run on the host; int8 `Exp` would spend most of its range on far pixels.
2. **`align_corners` upsamples become two constant MatMuls** each (exact). The NPU has no kernel for this Resize.
3. **Narrower SiLU ranges.** MinMax calibration gives a SiLU input a range such as [-23, 18], which leaves few codes where SiLU varies and shows up as bands in the depth map. The export saturates SiLU inputs below -4 and above the average per-image maximum. For the nano model, correlation with fp32 rises from 0.977 to 0.992 (TFLite), at no run-time cost.

## License

The YOLO26 weights are licensed under AGPL-3.0, or the Ultralytics Enterprise License.
