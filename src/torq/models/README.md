# Model export guide

Common setup, flags and artifact conventions for `torq-export-model`. Exporters expose different subsets of these options; run `torq-export-model <model> --help` for the supported flags and defaults.

Model recipes: [Qwen](qwen/README.md), [Gemma 3 / FunctionGemma](gemma3/README.md), [LFM2.5](liquid/README.md), and [LFM2-VL](liquid/README_VL.md).

> [!IMPORTANT]
> In Torq-tools v0.10.0 `-c/--context-length` replaces `-t/--max-gen-tokens` for static decoder export and inference.  Dynamic ONNX inference now uses `--max-new-tokens` for its output limit.
> Exporter constructors and static runner constructors and loaders take `context_length`, dynamic runner constructors and loaders take `max_new_tokens`. The shared decoder `run()` method takes `token_limit` for an optional per-call override.

## Setup and pipeline

Install the project in a virtual environment as described in [CONTRIBUTING.md](../../../CONTRIBUTING.md#development-environment). Authenticate with `hf auth login` or set `HF_TOKEN` for private or gated Hugging Face repositories. Source models are downloaded on first use unless a local source is supplied.

A normal run loads or exports source ONNX, makes the model static or prepares a symbolic decoder, applies graph edits, optionally quantizes, then compiles to Torq VMFB. Exporters that support validation compare the edited model with the source. See the model guides for supported validation, defaults and limitations.

## Common export flags

| Flag | Meaning |
|---|---|
| `-s, --model-size` | Select a checkpoint; choices and defaults depend on the model |
| `-c, --context-length N` | Static decoder context / KV-cache capacity (2048 by default, 256 for Qwen3) |
| `--instruct-model` | Select an instruct-tuned checkpoint, where available |
| `--hf-repo`, `--hf-repo-subdir` | Override the source repository and optional subdirectory |
| `--onnx-source-dir DIR` | Use local source ONNX and skip downloading; include configuration, tokenizer metadata and chat templates required by the model |
| `--models-dir DIR` | Source and export base directory (default: `models`); see model guides for path conventions |
| `--extract-embeddings` / `--no-extract-embeddings` | Move the embedding table to host-side `token_embeddings.npy`; enabled by default for Gemma, Liquid and Qwen; SmolLM2 offers it disabled by default |
| `--trim-vocab` | Keep selected token groups and safety tokens; emit `token_id_lut.npy` |
| `--trim-vocab-groups` | Groups to keep: `latin`, `punct`, `digits`, `digits-non-latin`, `other` (default: `latin punct digits`) |
| `--split-lm-head` / `--no-split-lm-head` | Write `transformer.onnx` (hidden states) and `lm_head.onnx` (hidden states → logits) separately; enabled by default where offered |
| `--no-batch-prefill` | Export a single-token decoder |
| `--batch-prefill-sizes 1,N,…` | Override release or probed sizes. Cannot be combined with `--no-batch-prefill` |
| `--dynamic-models` | Export dynamic CPU models; disable static-only options such as split LM head and batched prefill when required |
| `--weight-quantization {int4,int8,none}` | Block-size-32 DequantizeLinear MatMul weight quantization; Qwen and Gemma default to INT4 |
| `--gptq` / `--no-gptq` | Use hosted GPTQ INT4 weights for a supported default source, or round-to-nearest weights |
| `--gptq-checkpoint DIR` | Use a local compressed-tensors GPTQ INT4 checkpoint (group size 32); it must belong to the source checkpoint |
| `--dynamic-quantize` | Dynamic INT8 quantization before compilation; disables weight-only quantization |
| `--dynamic-quantization-skip-model COMPONENT…` | Copy selected components through without dynamic quantization |
| `--skip-torq` | Stop after ONNX processing |
| `--skip-validation` | Skip ONNX Runtime validation of edited models |
| `--compile-flags …` | Extra compiler flags, placed last on the command line; override the validated model flags |

The static decoder context is shared by the tokenized prompt and generated continuation. Pass the exported capacity as `--context-length` for static ONNX inference. Use `--max-new-tokens` to cap the generated continuation in dynamic ONNX inference.

Hosted GPTQ weights must match the source model. Source overrides use round-to-nearest unless you supply a matching local checkpoint. See the model guide for supported hosted checkpoints and [Qwen calibration](qwen/int4quant/README.md) for a calibration recipe.

Embedding extraction can be disabled to trade inference speed for lower host memory usage. LM-head splitting can also be disabled to produce a unified decoder, at the cost of slower prefill.

## Graph-edit controls

Exporters supporting graph-edit customization accept the following options:

| Flag | Meaning |
|---|---|
| `--view-graph-edits` | Print the merged graph-edit plan and exit before export or GPTQ downloads |
| `--apply-graph-edit NAME[:ARGS]` | Override an edit or append a registered edit; repeatable, with YAML arguments |
| `--exclude-graph-edit NAME` | Exclude an edit by registered class name; repeatable |
| `--apply-graph-edits-from-file FILE` | Load edits from YAML |
| `--exclude-graph-edits-from-file FILE` | Load exclusions from YAML |
| `--dump-after-edit[=EDITS]` | Save structural ONNX snapshots after all edits or a comma-separated list of edit names |

Precedence is command line > file > defaults. Overrides retain the default edit's position, new edits append once per editor, and exclusions apply last.

## Compiler setup and flags

Use the compiler version listed in the model's `compile_flags.json`. Each version entry has `common` flags and optional component-specific groups such as `transformer` and `lm_head`. The exporter prefers an exact version match. Alpha, beta and release candidate wheels can use the corresponding final release entry with a warning. For example, `3.0.0b3` can use `3.0.0` flags, but compatibility is not guaranteed. When there is no matching entry, the exporter warns and uses the compiler defaults. Symbolic exports with a timestamped development wheel use the latest model flags and log the selected version. User `--compile-flags` come last.

The compiler Python package provides the compilation API and weight quantization tools. For binary compilation fallback, set `TORQ_COMPILER_PATH=/path/to/torq-compile` (or use `--compiler-path`); otherwise `torq-compile` is resolved on `PATH`.

Each variant records its effective flags in `compile_flags.json`. The standalone driver reuses that snapshot:

```sh
python -m torq.utils.compile /path/to/transformer.onnx -o /path/to/transformer.vmfb
```

For slow compiles, append `--torq-show-pass-progress` to `--compile-flags`.

## Output variants and runtime assets

Model guides show the exact directory trees. Topology selectors such as vocabulary trimming and LM-head splitting get separate paths. Compilation uses the selected base or quantized variant; it does not rebuild other variants' compiled files. Regenerating a variant removes its stale compiled artifacts, while compiled base models can survive a run that uses the base ONNX only as input to quantization. Always deploy the artifacts from the selected variant together.

For SmolLM2, `--split-lm-head` writes under `export/split_lm_head/` in the model directory. The unified decoder uses `export/` directly.

The shared exporter puts `.vmfb` and imported `.mlir` files in that variant's `compiled/` directory. The `.mlir` files are diagnostic artifacts and are unnecessary on the board. Qwen uses its own Torq output layout, shown in its guide.

Configuration, tokenizer files, chat templates, embeddings and vocabulary tables accompany the variants. When compiler flags include `--torq-convert-io-dtype`, `compiled/` receives runtime-dtype tables (bf16 embeddings and int32 token IDs). Ship the tables beside the VMFB that consumes them.

## Batched prefill

LFM2.5, Gemma 3 (including FunctionGemma), Qwen, SmolLM2 and the LFM2-VL text decoder can export one decoder with symbolic token count `sequence_length`. Batch remains 1; position inputs and state capacities stay static. One compiled function supports decode (`S=1`) and the selected prompt chunk sizes. Split LM heads and vision components keep their own static entry points.

Install `torq-compiler` v3.0.0 in the host export environment. This LFM2.5 230M recipe selects two explicit prefill sizes for a first board run.

```sh
torq-export-model liquid -s 230m --batch-prefill-sizes 8,32
```

The export adds decode size 1 and writes `transformer.vmfb`, `lm_head.vmfb`, the config and tokenizer files, and `token_embeddings.npy` under `models/liquid-2p5-230m/export/split_lm_head/fp32/static/compiled/`. Copy those runtime files together to the board. From the `torq-examples` root on the board, with the matching runtime wheel installed, run:

```sh
python LiquidAI/LiquidAI-LFM2.5/src/infer.py -m /path/to/bundle/transformer.vmfb \
    --instruct-model --no-refresh
```

Startup logs the active chunk sizes. Use a prompt of at least eight tokens to exercise a batch in this example. Repeat the board inference command with `--no-batch-prefill` for a single-token comparison on the same VMFB.

Compiled LLM exports use batched prefill by default. Omit `--batch-prefill-sizes 8,32` to use a matching release profile or probe for sizes if none matches. The [size probe](../model_export/doc/prefill_sizes.md) measures projections from the final decoder graph, can take several minutes on a cold cache, and writes its report under the model directory's `prefill-probes/`. A failed probe asks for explicit sizes.

ONNX-only exports default to single-token decode. Pass `--skip-torq --batch-prefill-sizes 8,32` to save symbolic ONNX, then pass the sizes to the compiler if compiling the ONNX separately. Sizes must be distinct positive integers within `--context-length` (the context capacity), with at least one size greater than 1.

Use `--no-batch-prefill` for single-token decode. This replaces both `--batch-prefill 0` and `--batch-prefill 1`. For N greater than 1, replace `--batch-prefill N` with `--batch-prefill-sizes N`. Use a separate `--models-dir` when keeping both builds, since static and dynamic batch-prefill builds use the same output layout. Dynamic CPU exports and Qwen's `--split-model` disable batched prefill and reject explicit sizes. `--split-lm-head` is supported.

Use compiler and board runtime wheels from the same release or source revision. For batched prefill, the compiler must list `--torq-batch-sizes` in `torq-compile --help`. Compiler 3.0.0 release profiles cover selected SL2610 split-head exports by model, precision, and context length. Explicit sizes override the recorded sizes. If the compiler lacks batch-size support, the default export warns and falls back to single-token decode. Explicit sizes require compiler support when compiling.

The exporter passes `--torq-batch-sizes=1,...` and `--iree-scheduling-optimize-bindings=false` to the decoder only. The latter protects dynamic state outputs on affected compiler builds. Tiling diagnostics can include rejected candidate layouts. The exporter reports each VMFB path after a successful compile and saves the effective flags for each ONNX component in `compile_flags.json`.

On `--torq-hw SL2610` targets (the default), symbolic decoders reserve 32 MiB for NSS programs by default. The release profiles reserve 384 MiB for Qwen GPTQ and LFM2.5 350M FP32 at both context lengths, and for LFM2.5 350M W8A8 at 2048 tokens. Other targets use the compiler default. Use `--compile-flags --torq-max-nss-programs-size=...` to override the budget in bytes. The diagnostic reports the remaining space after earlier specializations have been allocated.

The compiler stores `torq.batch_sizes` in the decoder entry point's VMFB reflection. The runner takes the largest supported chunk that fits the remaining prompt, advances position and updates its state, then decodes one token at a time.

## Read-only KV cache

Qwen, Gemma 3, LFM2.5 and SmolLM2 support read-only KV caches. Fixed-size exports use time-major `[1, L, 2 * kv, D]` inputs. Symbolic batch-prefill exports use head-major `[1, 2 * kv, L, D]` inputs with contiguous K heads followed by V heads. The `present.*.key_value` output returns the new rows in the input layout. Runners infer the row axis from model metadata and write those rows at `position_ids`.

## Validation

Validate fp32 ONNX with ONNX Runtime and compiled models on the target. Check model-specific validation limitations before relying on the export result.

## ONNX BF16 breaking changes

The exporters reject BF16 source ONNX, and Moonshine and Moonshine Streaming have removed `--dtype bf16`. Re-export from the original FP32 source. The validated compiler flags select BF16 for VMFBs, and `--torq-convert-io-dtype` controls their public I/O dtypes.

## Standalone weight quantization

Quantization can also be a **separate step** applied to the fp32 static ONNX, using the `torq-quantize-model` tool from the `torq-compiler` dependency (`torq.lab.quantization.onnx`; see the torq-compiler user manual for the full flag reference). It quantizes MatMul weights to int8 or int4 and can emit a DequantizeLinear (DQL) model or bake the quantization error into fp32 weights.

### 1. Export the fp32 static ONNX (quantization input)

Skip compilation to keep the fp32 static graph and the host tables used by sensitivity analysis. For example, with Gemma:

```sh
torq-export-model gemma3 \
    --instruct-model \
    --trim-vocab \
    --weight-quantization none \
    --skip-torq
# fp32 ONNX: models/<repo>/export/trim/split_lm_head/<dtype>/static/ (transformer.onnx, lm_head.onnx, ...)
```

### 2. Quantize

Quantize each model of the export directory (`transformer.onnx`, `lm_head.onnx`) the same way:

```sh
# int8 (ORT-matching asymmetric uint8, block_size 32) as a DQL model
torq-quantize-model weights -i transformer.onnx -o transformer_int8_dql.onnx --bits 8

# int4 (signed [-8,7], block_size 32)
torq-quantize-model weights -i transformer.onnx -o transformer_int4_dql.onnx --bits 4

# Dequantized fp32 (quantization error baked in using scales rounded through bf16).
torq-quantize-model weights -i transformer.onnx -o transformer_int8_dequantized.onnx \
    --bits 8 --dequantize-weights

# Keep the lm_head at full precision
torq-quantize-model weights -i transformer.onnx -o out.onnx --bits 4 --skip-layers lm_head
```

Output modes: `--bits N` → DQL model; `--bits N --dequantize-weights` → model with dequantized fp32 weights. Compile with `--torq-convert-dtypes` for bf16.

### 3. Per-layer sensitivity → mixed int8/int4 config (optional)

`analyze` measures each MatMul's quantization impact (KL divergence vs fp32) and writes a per-layer quantization config. It needs the `token_embeddings.npy` (and `token_id_lut.npy` for trimmed-vocab models) from the FP32 ONNX export directory. In the current config format, set a layer entry to `null` to leave its weights unquantized. Replace legacy entries such as `"lm_head": {"bits": 16}` with `"lm_head": null`.

```sh
torq-quantize-model analyze weights -i transformer.onnx -o sensitivity.json \
    --config-output quant_config.json \
    --embeddings token_embeddings.npy \
    --token-lut token_id_lut.npy \
    --bits 4 8

# then quantize from the config (mixed precision), dequantized to fp32
torq-quantize-model weights -i transformer.onnx -o transformer_mixed_dequantized.onnx \
    --config quant_config.json --dequantize-weights
```

### 4. Compile the quantized model

For a standalone compile (outside the pipeline), both DQL and dequantized outputs are directly importable by IREE.

The [compile helper](#compiler-setup-and-flags) loads the validated flags recorded in the export directory:

```sh
python -m torq.utils.compile transformer_mixed_dequantized.onnx -o transformer.vmfb
```

In a torq-compiler-only environment (no torq-tools), invoke `torq-compile` with each flag from `compile_flags.json` in the export dir.

When the saved flags include `--torq-convert-io-dtype`, a standalone compile also needs matching runtime tables (see [runtime assets](#output-variants-and-runtime-assets)). It does not stage them as the export pipeline does. To convert tables manually:

```sh
python -c "import numpy as np, ml_dtypes; np.save('token_embeddings.npy', np.load('token_embeddings.npy').astype(ml_dtypes.bfloat16)); np.save('token_id_lut.npy', np.load('token_id_lut.npy').astype(np.int32))"
```

### 5. Benchmark (optional)

Compare quantized variants over a standard question set:

```sh
python -m torq.utils.benchmark run \
    -m model_int8.vmfb --instruct-model -o results_int8.json
python -m torq.utils.benchmark compare \
    -a results_int8.json -b results_mixed.json \
    --name-a "int8" --name-b "mixed int8/int4" -o comparison.md
```
