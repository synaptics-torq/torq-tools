# Contributing

Thanks for taking the time to improve `torq-tools`. This project is used by compiler developers, application engineers, AI/ML researchers, and people who are just starting to adapt models for Torq. You do not need to know every part of the repository before contributing; a small, well-tested change is often the most useful kind.

This guide focuses on the most common contribution paths: ONNX graph edits, model export pipelines, command line tools, and shared utilities.

## Development Environment

A virtual environment for Python development is highly recommended. The first step is to install dependencies:

```bash
cd torq-tools
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tests/requirements.txt
```

CI installs only `tests/requirements.txt`. Keep it up to date when tests need additional packages, including Jinja2 for Hugging Face chat templates. Tokenizer and mocked exporter tests should run without PyTorch or model downloads.

Install optional extras only for workflows that need them:

```bash
python -m pip install -e '.[moonshine]' --extra-index-url https://download.pytorch.org/whl/cpu
```

Moonshine Streaming is the exception: it requires `transformers` 5.x, which is incompatible with the `optimum`-based exporters (they cap `transformers` below 4.58). Do **not** layer it onto the base environment: installing it there
produces pip resolver conflicts and breaks the `optimum`-based exporters. Set it up in a dedicated virtual environment (see [README.md](README.md#moonshine-streaming-separate-environment)):

```bash
bash src/torq/models/moonshine_streaming/install_requirements.sh
source .venv-moonshine-streaming/bin/activate
```

The script installs torq-tools in editable mode with `--no-deps` (skipping the base `optimum`/`transformers` 4.x pins) plus the complete pinned requirements.

Generated model artifacts should stay in ignored locations such as `models/`, `.torq/`, or pytest `tmp_path`. Large generated files like `.onnx`, `.vmfb`, and `.mlir` are usually better to reproduce from commands than to commit.

## Adding Graph Edits

Graph edits live under `src/torq/graph_edit/edits/`. Pick the domain module that best matches the operator family, such as `arithmetic.py`, `shape.py`, `padding.py`, `conv.py`, `rnn.py`, `transformer.py`, or `artifacts.py`. If a helper is useful to more than one edit, `_helpers.py` is the right home for it.

Most edits subclass `OnnxGraphEdit` from `src/torq/graph_edit/onnx.py` and implement three small methods:

- `match(node)`: decides whether this edit applies. Try to keep this narrow so unrelated graphs are left alone.
- `transform(node)`: performs the graph change.
- `finalize(node)`: optional cleanup or metadata work after the transform.

If the edit should be part of the public graph-edit API, export it from `src/torq/graph_edit/edits/__init__.py`. Add a convenience method to `CommonGraphEditsMixin` when model exporters should call the edit through the fluent editor API.

> [!TIP]
> Put graph edits that do not depend on one model's node names in the shared `torq.graph_edit.edits` package (with a `CommonGraphEditsMixin` method, or in `CombineKVCacheMixin` when they work on its combined caches), even when only one exporter uses them. Keep only edits tied to one model's node names in `src/torq/models/<model>/_graph.py`. See [Model Export Pipelines](#model-export-pipelines) for how model-specific graph editors fit into the exporter flow.

A few details make graph edits easier to review and safer to reuse:

- Match operators, connections, constant parameters and graph interfaces rather than exporter-generated internal names. Keep generated names stable when changing only selection. Attention edits trace the cache update to distinguish self-attention from cross-attention; sliding layers use the cache input index.
- Keep the changed subgraph as small as practical.
- Preserve tensor names, shapes, dtypes, and `export_dtype` intentionally.
- Use `requires_shape_inference = True` when later logic needs inferred shapes; shape inference reimports the graph, so it is worth being deliberate.
- Use `torq.utils.onnx.infer_shapes` rather than `onnx.shape_inference.infer_shapes`: it also handles models above the 2 GB protobuf limit. To make shape arithmetic static after fixing I/O dimensions, call `OnnxGraphEditor.freeze_shape_seeds()` instead of writing a model-specific evaluator.
- Let `OnnxGraphEditor` handle cleanup and topological sorting unless the edit creates an artifact that needs an immediate check.
- Write generated ONNX or NumPy files to `tmp_path` in tests unless the fixture is intentionally stable and shared under `tests/data/graph_edit/`.

### Graph Edit Tests

For a matching-only change, run A/B edits on the same real model input with `--dump-after-edit` (or the editor’s `dump_path` and `dump_after_edit` arguments). Compare serialized `GraphProto` values exactly, including node order, names, shapes and attributes, and check that each edit matches the expected nonzero node count. Dumps omit weight payloads, so compare initializer values separately in the final models. Include renamed-node and unrelated-pattern cases in unit tests.

Every graph edit should have unit coverage under `tests/unit/graph_edit/test_<domain>.py`. The existing tests build tiny synthetic graphs with `onnx_graphsurgeon` and helpers from `tests/support/graph_edit.py`; that pattern is usually easier to understand than using a full exported model. Good unit tests cover the expected rewrite, no-match behavior, metadata, constants, and useful error paths without requiring ONNX Runtime.

Add ONNX Runtime integration coverage under `tests/integration/graph_edit/test_<domain>_accuracy.py` when the edit changes executed graph behavior or is meant to preserve numerical equivalence. The helpers `assert_model_outputs_close`, `run_model`, and `clone_graph` in `tests/support/graph_edit.py` are there to keep these tests compact. Integration modules normally use the domain marker plus `pytest.mark.ort`.

If you add a new graph-edit domain, add a pytest marker in `pyproject.toml`. The path-based markers in `tests/conftest.py` will still add `graph_edit`, `unit`, and `integration` for the existing test layout.

Useful commands:

```bash
python -m pytest tests/unit/graph_edit/test_<domain>.py
python -m pytest tests/integration/graph_edit/test_<domain>_accuracy.py
python -m pytest -m "graph_edit and not ort"
python -m pytest -m graph_edit
```

For bug fixes, it is helpful to add the failing test first. A small graph that reproduces the issue is usually the clearest way to show what changed and why.

## Model Export Pipelines

Common user-facing flags, compiler setup, cache conventions and standalone quantization recipes live in the [shared model export guide](src/torq/models/README.md). Keep model READMEs focused on model-specific defaults, recipes and limitations; link to shared instructions instead of duplicating them. Public READMEs should explain supported workflows and actionable limitations; keep implementation history, experiment logs and speculative debugging notes out of them.

Model exporters live under `src/torq/models/<model>/`. Use `OnnxModelExporterBase` from `src/torq/model_export/onnx.py` for the generic ONNX lifecycle, including encoder-only exports. Use `DecoderModelExporterBase` from `src/torq/model_export/decoder.py` when a component implements the token decoder contract. A model with both an encoder and a decoder can use this base and keep encoder preparation and cross-attention state in its own exporter. A complete exporter normally handles source model loading, static conversion, post-static graph patches, validation, and optional Torq compilation.

The existing model directories use this layout:

- `export.py`: CLI argument handling and the exporter class.
- `_graph.py`: optional model-specific `OnnxGraphEditor` subclass and IO-shape helpers. Decoder-only exporters using only shared behavior instantiate `DecoderGraphEditor` directly; keep a local subclass only when it adds behavior. `DecoderGraphEditor` names the graph `model` and includes the common and combined-KV edits; every editor gets `from_onnx` from `OnnxGraphEditor`.
- `_inference.py`: runtime wrappers used for validation and demos.
- `infer.py` or `validate.py`: user-facing inference and validation entry points.

Static decoder exports default to a 2048-token context. Qwen3 defaults to 256 tokens based on the loaded source configuration. Keep explicit capacity overrides available in the CLI and Python exporters.

For decoder-only models, implement `validate_onnx()` by calling `validate_decoder_only_onnx()` from `src/torq/model_export/validation.py` with the model's static and dynamic runner classes, rather than writing the prompt loop by hand. It compares the export against the unedited source ONNX and keeps the prompt set and pass/fail reporting consistent across models.

Static and symbolic exports compare decode logits against the source model, teacher-forced past position 256 and past any sliding window, with `validate_long_context`. `validate_decoder_only_onnx` calls it; exporters with their own validation loop call it directly. For sliding-window models, pass `sliding_window` when the static capacity (`--context-length`) exceeds the window defined in the model's configuration.

Vocabulary selection lives in `torq.model_export.vocab_trimming`: reuse `build_trimmed_vocab_spec` for tokenizer groups and required special tokens, then apply the selected original IDs through shared graph edits. Keep tokenizer-only tests in `tests/unit/model_export/` so the default suite runs them without model downloads.

Architecture-compatible checkpoints should share an exporter. FunctionGemma uses `torq-export-model gemma3 --functiongemma`, with optional source overrides, rather than a separate model package. Its validation supplies tool definitions through `runner_kwargs` and a tool prompt through `prompts`; `max_inp_len` covers the complete prompt independently of the prefill chunk size. Never reuse a quantized checkpoint from another source model.

Each exported variant must carry its runtime sidecars so its directory can be staged independently. The shared ONNX exporter copies JSON metadata, Jinja templates, tokenizer model/vocabulary files, and NumPy tables through export, quantization, and compilation with `_copy_runtime_assets()`. Keep stage-specific `compile_flags.json` snapshots separate. After a successful compile, record the effective flags by ONNX component stem for standalone recompilation. Batch sizes belong in the decoder's flags and VMFB entry-point reflection. Compilation stages runtime tables in the dtype requested by `--torq-convert-io-dtype`.

The decoder base defaults to the component key `model`. Set `decoder_component` to the token decoder key for a multi-component graph, or to `None` when the decoder is split across graphs. Only that component receives symbolic token validation and batch sizes. Supply the release profile repository only for eligible topologies. Record each component's precision after quantization succeeds so skipped components retain their source precision. Automatic batch sizing uses the decoder graph that will be compiled. Keep probed sizes local to the compile call so a later invocation can resolve its own target and flags. For dynamic INT8, keep activation quantization and the output rescale around each `MatMulInteger` when extracting a representative projection. See the [batch-prefill size probe](src/torq/model_export/doc/prefill_sizes.md) for the supported graph patterns and sizing limits.

Rotary decoders must apply `PrecomputeRotaryTables` (with the static capacity) in their post-static patches. bf16 holds integers exactly only up to 256 and rounds the rotary angle, so `Sin`/`Cos` computed from `position_ids` lose their phase at longer contexts. The edit splits each position into high and low digits, selects cos/sin of both partial angles from small fp64 tables with one-hot MatMuls (exact in bf16), and combines them with the angle-addition identities. Weight quantizers must skip the table MatMuls (`PrecomputeRotaryTables.TABLE_NAME`). Capacities up to 256 keep their original graphs. Exports from transformers older than 4.45 instead gather rows of a per-layer cos/sin cache; `ReplaceLegacyRotaryCache` turns those into one-hot MatMuls over a static table, and quantizers skip them by `ReplaceLegacyRotaryCache.TABLE_NAME`.

Exporter options should represent useful deployment choices. Keep host embedding extraction and LM-head splitting optional: embedding lookup in the compiled model saves host memory at a performance cost, and a unified decoder remains valid with slower prefill. Let the compiler handle implicit broadcasting, integer-to-bf16 casts and LM-head tiling rather than adding exporter workaround switches. Moonshine exports use separate KV tensors and fold encoder-cache generation into the encoder.

Shared cache, causal-mask and position-index edits accept `chunk_len=None` to retain a symbolic sequence length. Derive S from tensor shapes and add the current position only to its values. Keep position inputs and cache capacities static. Read-only caches support this mode for linear and sliding/ring layers, including chunks larger than the ring. Keep known nonsliced axes when constructing dynamic slices: erasing those annotations can restore independent unknown dimensions after specialization. Gemma, Qwen and SmolLM2 projection and head-merge reshapes use `ResolveAttentionReshape` to infer the token axis while keeping head dimensions constant, including targets with a constant batch dimension. Omit unbatched model NSS program-space settings for symbolic decoders; preserve explicit user overrides rather than scaling the old budget. The small decoder and short-convolution checks in `tests/integration/graph_edit/test_dynamic_prefill_accuracy.py` compare symbolic execution with static chunks and sequential decode.

Supported static decoders read their KV caches without writing them. After `combine_kv_io_tensors` and any Hugging Face GQA grouping, call `read_only_kv_cache` with the step's chunk length, or `None` for symbolic batch prefill. Fixed-size caches are time-major `[1, L, 2 * kv, D]`. Symbolic caches are head-major `[1, 2 * kv, L, D]`, which makes each head contiguous. Each `present.*` output holds only the step's new rows in the input layout. Symbolic `present.*` outputs use `[1, 2 * kv, sequence_length, D]`, sharing the token input's sequence symbol. Liquid VL uses full-cache writeback for its runtime and image-prefill chain.

Static runners take cache shapes from the model's inputs. `DecoderOnlyRunner._update_cache` uses the differing axis to write returned rows at the step's position. Full-size states, such as convolution states, replace their inputs. Sliding-layer caches listed in `_ring_caches` wrap at `position % capacity`.

Exporters keep weights on disk between pipeline stages, so models far beyond the 2 GiB protobuf limit export without materializing every weight at every stage. Load sources and saved components with `load_onnx_lazy` (`torq/utils/onnx.py`): it reads the graph and tags each external tensor with its data directory. INT32/INT64 initializers are loaded inline so ONNX shape inference can read shape and position controls; floating-point and packed quantized weights remain lazy. `gs.import_onnx` wraps those tensors in `LazyValues`, so an edit reads a weight only when it touches `Constant.values`. Prefer `.shape` / `.dtype` in `match()`; `.values` loads the array and keeps it for the editor's lifetime. Save lazy models with `save_onnx` (or `self._save_component_model`), never plain `onnx.save`: it copies untouched weights file-to-file and writes edited or new ones. Run the in-memory onnx checker or an ORT session built from a lazy model's bytes inside `with external_data_cwd(model):`, since both resolve external data from the working directory.

Tests under `tests/unit/model_export/` cover shared export infrastructure using synthetic models and `tests/support/model_export.py`, without importing concrete model exporters or pinning their graph-edit plans or checkpoint mappings. Every `compile_flags.json` must contain the exact compiler version pinned in `pyproject.toml`. Leave `torq-compiler` unpinned in `tests/requirements.txt` so local installs can keep a development wheel. CI uses `--all-releases torq-compiler` to test the latest compatible public wheel, including prereleases, and checks flag coverage through the exporter. Before releasing, also run the suite with the stable compiler pinned in `requirements.txt`. When verifying batch prefill with a source build, use a v3.0.0 compiler wheel and the runtime from the same compiler revision. Test graph rewrites once under `tests/unit/graph_edit/`. The integration test in `tests/integration/model_export/test_prefill_probe.py` compiles one synthetic projection at sizes 1 and 4 to check that the probe can read the installed compiler’s tile widths. Model-specific export validation, full Hugging Face downloads and full-model Torq compiler runs belong to the separate model-validation CI or manual checks.

For pipeline-level changes, please run a manual end-to-end export when the dependencies are available and record the exact command and result in the PR notes or patch summary. Common checks include:

```bash
python -m torq.models.<model>.export --skip-torq
torq-export-model <model> --skip-torq
```

The compiler converts dtypes for the standard exports: each model's validated flags in `compile_flags.json` include `--torq-convert-dtypes`. Use the original FP32 ONNX when testing exporter and sensitivity analysis changes. If the change affects Torq compilation, also run the exporter without `--skip-torq` with `torq-compiler` installed, or point the run at a compiler with `TORQ_COMPILER_PATH` / `--compiler-path`.

The 3.0.0 batch-prefill profiles record the board-tested decoder sizes and compiler overrides by model, precision, and context length. The exporter uses matching sizes by default and probes when no profile matches. To re-evaluate a profile after changing the graph or compiler flags, run the [standalone probe](src/torq/model_export/doc/prefill_sizes.md) and test its recommendation with `--batch-prefill-sizes`. Verify the chosen sizes against VMFB reflection on the board before updating a release profile.

### Graph Edit Harness

Exporters declare their default graph edits *declaratively* rather than calling editor methods imperatively. Each exporter overrides `graph_edit_blocks()` (on `OnnxModelExporterBase`) to return an ordered `dict[str, list[EditSpec]]`, where each block is a contiguous run of edits applied to one component/graph. An `EditSpec` is just an edit's registered name (its `OnnxGraphEdit` class name) plus positional constructor args. Args that are only known at export time (e.g. a `cur_len` tensor) are written as `ctx("name")` placeholders and resolved from a context mapping passed to `OnnxGraphEditor.apply_specs(specs, harness, context)`.

Inside `make_static` / post-static patches, replace imperative edit calls with `editor.apply_specs(self.graph_edit_blocks()[block], self._harness, context)`. Non-edit editor operations (IO fixing, KV combining, input reordering, `to_onnx`) stay imperative and simply bracket the `apply_specs` calls. Use context placeholders for output paths and vocabulary arrays so viewing the plan does not require loading the graph or generating runtime assets.

This wires up the shared CLI flags automatically once you call `add_graph_edit_harness_args(parser)` and, in `export_<model>_from_args`, `exporter.set_graph_edit_harness(GraphEditHarness.from_args(args))` plus the `--view-graph-edits` short-circuit:

```python
exporter.set_graph_edit_harness(GraphEditHarness.from_args(args))
if args.view_graph_edits:
    print(render_graph_edit_plan(exporter.describe_graph_edits()))
    return
```

The view path must return before export, compilation, or quantization-checkpoint downloads. When migrating an imperative exporter, compare before/after per-edit dumps on the same source and compare final initializer values and runtime tables separately.

Users then get `--apply-graph-edit NAME[:ARGS]` (repeatable, YAML args), `--apply-graph-edits-from-file FILE`, their `--exclude-graph-edit` / `--exclude-graph-edits-from-file` counterparts, and `--view-graph-edits`. Precedence when merging is flags > file > defaults: an overriding edit keeps the default's position, brand-new edits are appended (once per editor instance), and excluded edits are removed last.

The harness core and registry live in `src/torq/graph_edit/harness.py`; add unit coverage under `tests/unit/graph_edit/test_harness.py`.

`OnnxGraphEditor` supports per-edit intermediate dumps for manual graph inspection: pass `dump_path` and `dump_after_edit` (``"all"`` or a comma-separated edit-name list), and the editor writes the current graph after each matching edit as `<export-dir>/intermediates/0001_<EditName>_<component>.onnx`. Each editor continues from the highest index already written for its component, so snapshots stay ordered across static and post-static editor instances. Dump weights are always externalized before their `.data` sidecar is discarded, leaving lightweight structural snapshots regardless of `--split-weights`. The shared CLI flags `--dump-after-edit[=EDITS]` (graph-edit harness args) and `--split-weights` (ONNX args) remain orthogonal: `GraphEditHarness` stores the dump trigger (validated like the other edit names), while `OnnxModelExporterBase` stores `split_weights` for final component exports only. An exporter opts in by (a) passing `split_weights=args.split_weights` through to its `super().__init__`, (b) adding `**self._editor_dump_kwargs(final_path)` at each `OnnxGraphEditor` construction site (the kwargs stay empty when the flag is off), and (c) routing any post-export component re-saves through `self._save_component_model`. It saves in-progress components split (tensor data above 1024 bytes goes to the adjacent `<model>.onnx.data`; see `save_onnx` in `torq/utils/onnx.py`), and `export_onnx` writes the final layout: a single file for components that fit the 2 GiB limit unless `--split-weights` is set.


## Tools and Utilities

Standalone tools live next to the domain they serve: ONNX cleanup under `src/torq/model_export/`, model benchmarking under `src/torq/utils/benchmark/`. Shared helpers live under `src/torq/utils/`. Generic model-workflow tools (ONNX quantization, TFLite static-shape conversion) ship in the `torq-compiler` package (`torq.lab`).

For new or updated tools, it is easiest to keep the command line wrapper thin and put the behavior in importable functions. Then tests can call those functions directly, with CLI-level tests reserved for argument parsing, file wiring, or user-visible behavior.

For ONNX tools, tiny synthetic models in the test are preferred over checked-in binaries. Please update `README.md` when a command, option, output artifact, or supported workflow changes.

## Before Review

Run the focused tests for the code you touched, then broaden to the relevant suite when the change affects shared behavior. For Python changes, please remove unused imports, variables, classes, and functions before handing off.
