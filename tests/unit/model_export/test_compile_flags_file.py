# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Model-local ``compile_flags.json``: the validated torq-compile flag set for
a model lives in a visible data file next to its exporter. The exporter
applies it to every compile (so no ``--compile-flags`` are needed for an
optimal export) and records it in each export variant dir, so a standalone
compile of a pre-exported model — possibly in an environment without
torq-tools — picks the flags up from the dir instead of the user having to
know them."""

import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import torq.model_export.onnx as me
from torq.utils.compile import COMPILE_FLAGS_FILE, select_compile_flags_entry
from support.model_export import StubDecoderExporter, StubExporter

pytestmark = pytest.mark.unit

# torq-compile 2.2.1 host/CSS pipeline bug workaround (dynamic-quantize models).
HOST_CSS_WORKAROUND = ["--torq-disable-host", "--torq-disable-css"]
# Validated for the LLM exporters only (gemma3, qwen).
STREAM_SCHEDULE_FLAG = "--torq-prefetch-algorithm=stream-schedule"


@pytest.fixture(autouse=True)
def _pin_compiler_version(monkeypatch):
    """Exports resolve their flag set against a pinned compiler version
    (matching ``_flags_file``'s default) rather than the environment's.
    """
    monkeypatch.setattr(me, "get_iree_version", lambda compiler_path=None: "2.2.1")


def _validated_versions(data: dict) -> list[str]:
    """The compiler versions a parsed flag file validates: the top-level
    version keys (per-version schema) or the ``version`` list (flat schema).
    """
    return data.get("version") or list(data)


def _flags_file(
    tmp_path: Path,
    flags: list[str],
    dynamic_quantize: list[str] | None = None,
    version: str = "2.2.1",
) -> Path:
    entry = {"common": flags}
    if dynamic_quantize is not None:
        entry["dynamic_quantize"] = dynamic_quantize
    path = tmp_path / "model" / COMPILE_FLAGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({version: entry}, indent=2) + "\n")
    return path


def _tiny_matmul_model(*, symbolic=False) -> onnx.ModelProto:
    """Small model with a MatMul so the quantize/convert stages have work."""
    name, shape = ("inputs_embeds", [1, "sequence_length"]) if symbolic else ("x", [1])
    weight = np.ones((4, 8), dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", [name, "W"], ["y"]),
        ],
        "main",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [*shape, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [*shape, 8])],
        [numpy_helper.from_array(weight, name="W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def _exporter(tmp_path: Path, **kwargs) -> StubExporter:
    exporter = StubExporter(tmp_path, {"model": _tiny_matmul_model()}, **kwargs)
    exporter.export_onnx(validate=False, cleanup=False)
    return exporter


def test_source_tree_model_flag_files_are_complete():
    """The chip-compiled exporters ship a validated flag file (guards against
    drift)."""
    models_dir = Path(me.__file__).parent.parent / "models"
    for model in ("gemma3", "smollm2", "liquid", "moonshine", "moonshine_streaming"):
        path = models_dir / model / COMPILE_FLAGS_FILE
        assert path.is_file(), f"missing validated flags for {model}"
        data = json.loads(path.read_text())
        for compiler_version, entry in data.items():
            assert entry.get("common"), f"{model} {compiler_version}: empty common flags"
        # The float-only moonshine_streaming exporter inlines the workaround
        # into common (it never compiles a dynamic_quantize variant); the
        # other models carry it as a dynamic_quantize group.
        entry = data["2.2.1"]
        has_workaround = (
            entry.get("dynamic_quantize") == HOST_CSS_WORKAROUND
            or set(HOST_CSS_WORKAROUND) <= set(entry["common"])
        )
        assert has_workaround, (
            f"{model}: 2.2.1 host/CSS workaround (torq-compile 2.2.1 host/CSS "
            "bug) missing"
        )
    # moonshine is validated against the LLM flag set, not its own;
    # moonshine_streaming matches it, except versions that inline the
    # dynamic_quantize workaround into common (see above). The stream-schedule
    # prefetch is validated for the LLM only, so it is not part of the shared set.
    llm = json.loads((models_dir / "gemma3" / COMPILE_FLAGS_FILE).read_text())
    for model in ("moonshine", "moonshine_streaming"):
        data = json.loads((models_dir / model / COMPILE_FLAGS_FILE).read_text())
        for compiler_version, entry in llm.items():
            entry = {
                group: [f for f in flags if f != STREAM_SCHEDULE_FLAG]
                for group, flags in entry.items()
            }
            inlined = {"common": entry["common"] + entry.get("dynamic_quantize", [])}
            assert data.get(compiler_version) in (entry, inlined), (
                f"{model}: {compiler_version} flags drifted from the LLM set"
            )


@pytest.mark.ci
def test_installed_compiler_matches_shipped_flag_versions():
    """CI must resolve model flags for the installed compiler, including prereleases."""
    if not os.environ.get("CI"):
        pytest.skip("runs in CI only; local compiler/flag mismatches may be deliberate")
    try:
        installed = version("torq-compiler")
    except PackageNotFoundError as e:
        pytest.fail(f"torq-compiler not installed: {e!r}")
    models_dir = Path(me.__file__).parent.parent / "models"
    for path in sorted(models_dir.rglob(COMPILE_FLAGS_FILE)):
        rel = path.relative_to(models_dir)
        data = json.loads(path.read_text())
        assert select_compile_flags_entry(data, installed), (
            f"{rel}: no compile flags for installed torq-compiler {installed}"
        )


def test_pinned_compiler_has_entries_in_all_flag_files():
    """The torq-compiler pinned in pyproject (what a package install pulls
    in) must have an entry in every shipped ``compile_flags.json``, so a
    plain ``pip install torq-tools`` + export resolves each model's
    validated flags instead of warning and compiling without them."""
    import tomllib

    with open(Path(me.__file__).parents[3] / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    pin = next((d for d in deps if d.startswith("torq-compiler==")), None)
    assert pin, "pyproject.toml must pin torq-compiler==<version> exactly"
    pinned = pin.split("==", 1)[1]

    models_dir = Path(me.__file__).parent.parent / "models"
    for path in sorted(models_dir.rglob(COMPILE_FLAGS_FILE)):
        rel = path.relative_to(models_dir)
        data = json.loads(path.read_text())
        validated = _validated_versions(data)
        assert pinned in validated, (
            f"{rel}: pinned torq-compiler {pinned} not in validated "
            f"versions {sorted(validated)!r}; add a flag set validated for "
            f"{pinned} so package installs can export this model"
        )


@pytest.mark.parametrize("version", ["3.0.0a1", "3.0.0b3", "3.0.0rc1"])
def test_prerelease_compile_flags(version, caplog):
    final = {"common": ["--final"]}
    preview = {"common": ["--preview"]}
    assert select_compile_flags_entry({"3.0.0": final, version: preview}, version) == preview
    assert not caplog.records
    assert select_compile_flags_entry({"3.0.0": final}, version) == final
    assert f"for 3.0.0 with prerelease compiler {version}" in caplog.text
    assert select_compile_flags_entry({"3.0.1": final}, version) == {}
    assert select_compile_flags_entry({version: preview}, "3.0.0") == {}


def test_select_compile_flags_entry():
    data = {
        "2.2.0": {"common": ["--old"]},
        "2.2.1": {"common": ["--new"], "dynamic_quantize": ["--w8a8"]},
    }
    # Exact match only.
    assert select_compile_flags_entry(data, "2.2.1") == {
        "common": ["--new"], "dynamic_quantize": ["--w8a8"],
    }
    assert select_compile_flags_entry(data, "2.2.0") == {"common": ["--old"]}
    # Newer, older, dev-build, unknown, and unparseable versions get none.
    assert select_compile_flags_entry(data, "2.3.0") == {}
    assert select_compile_flags_entry(data, "1.5") == {}
    assert select_compile_flags_entry(data, "2.1.0") == {}
    assert select_compile_flags_entry(data, "0.dev0+20261015t152220z.g639d1ed") == {}
    assert select_compile_flags_entry(data, None) == {}
    assert select_compile_flags_entry(data, "not-a-version") == {}
    assert select_compile_flags_entry({}, "2.2.1") == {}


def test_get_iree_version_from_binary(tmp_path):
    """An explicit compiler path is versioned from its --version output."""
    import torq.utils.compile as tc

    script = tmp_path / "torq-compile"
    script.write_text("#!/bin/sh\necho 'IREE compiler version 2.3.0'\n")
    script.chmod(0o755)
    assert tc.get_iree_version(script) == "2.3.0"


def test_get_iree_version_falls_back_to_pip_package(monkeypatch, tmp_path):
    """The torq-compiler pip wheel's console script reports '(unknown)', so
    the installed package version is the fallback; a bare binary path with
    no package is unknown."""
    import torq.utils.compile as tc

    wheel_script = tmp_path / "torq-compile"
    wheel_script.write_text("#!/bin/sh\necho 'IREE compiler version (unknown)'\n")
    wheel_script.chmod(0o755)

    monkeypatch.setattr(tc, "version", lambda name: "2.2.1")
    assert tc.get_iree_version(wheel_script) == "2.2.1"
    assert tc.get_iree_version(tmp_path / "missing") == "2.2.1"
    wheel_script.write_text("#!/bin/sh\nexit 1\n")
    assert tc.get_iree_version(wheel_script) == "2.2.1"

    def missing(name):
        raise tc.PackageNotFoundError(name)

    monkeypatch.setattr(tc, "version", missing)
    assert tc.get_iree_version(wheel_script) is None
    assert tc.get_iree_version(tmp_path / "missing") is None


def test_export_onnx_writes_variant_snapshot(tmp_path):
    exporter = _exporter(tmp_path)
    exporter._compile_flags_file = lambda: _flags_file(tmp_path, ["--a"], ["--b"])
    exporter._auto_torq_compile_extras = lambda: ["--torq-max-nss-programs-size", me.TORQ_MAX_NSS_PROGRAMS_SIZE]
    exporter.export_onnx(validate=False, cleanup=False)

    snapshot = json.loads((exporter.export_dir / COMPILE_FLAGS_FILE).read_text())
    assert snapshot["flags"] == [
        "--a",
        "--torq-max-nss-programs-size", me.TORQ_MAX_NSS_PROGRAMS_SIZE,
    ]


def test_quantized_variant_snapshot_includes_dynamic_quantize_flags(tmp_path):
    exporter = _exporter(tmp_path, dynamic_quantize=True)
    exporter._compile_flags_file = lambda: _flags_file(tmp_path, ["--a"], ["--b"])
    exporter.dynamic_quantize_models()

    snapshot = json.loads(
        (Path(exporter._quantize_dir) / COMPILE_FLAGS_FILE).read_text()
    )
    assert snapshot["flags"] == ["--a", "--b"]


def _fake_compile(monkeypatch) -> list:
    calls = []

    def fake_export_torq(input_model, output_dir, **kwargs):
        calls.append(kwargs.get("compiler_args"))

    monkeypatch.setattr(me, "export_torq", fake_export_torq)
    return calls


def test_export_torq_applies_model_flags_before_user_flags(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    exporter = _exporter(tmp_path)
    exporter._compile_flags_file = lambda: _flags_file(tmp_path, ["--a"], ["--b"])
    exporter.export_torq(torq_compile_args=["--user"])

    assert calls == [["--a", "--user"]]


def test_symbolic_development_compiler_keeps_model_and_component_flags(tmp_path, monkeypatch):
    exporter = StubDecoderExporter(tmp_path, {}, batch_prefill=True)
    path = _flags_file(tmp_path, ["--common"])
    path.write_text(json.dumps({"2.3.1": {"common": ["--common"], "transformer": ["--component"]}}))
    exporter._compile_flags_file = lambda: path
    monkeypatch.setattr(me, "get_iree_version", lambda compiler_path=None: "0.dev0+supported")
    assert exporter._model_compile_flags(exporter._compile_flags_entry(), component="transformer") == ["--common", "--component"]


def test_export_torq_quantized_variant_gets_dynamic_quantize_flags(tmp_path, monkeypatch):
    calls = _fake_compile(monkeypatch)
    exporter = _exporter(tmp_path, dynamic_quantize=True)
    exporter._compile_flags_file = lambda: _flags_file(tmp_path, ["--a"], ["--b"])
    exporter.dynamic_quantize_models()
    exporter.export_torq()

    assert calls == [["--a", "--b"]]


@pytest.mark.parametrize("skip, sizes", [("body", "1,4"), ("model", "1,8")])
def test_mixed_precision_prefill_uses_declared_decoder(tmp_path, monkeypatch, skip, sizes):
    calls = _fake_compile(monkeypatch)
    monkeypatch.setattr("torq.model_export.prefill.check_batch_prefill_compiler", lambda _: None)
    exporter = StubDecoderExporter(
        tmp_path, {"body": _tiny_matmul_model(symbolic=True), "model": _tiny_matmul_model()},
        dynamic_quantize=True, decoder_component="body", prefill_profile_repo="repo", batch_prefill=True,
    )
    entry = {
        "common": ["--common"],
        "dynamic_quantize": ["--int8"],
        "batch_prefill": {"repo": {
            "fp32": {"256": {"decoder": ["--torq-batch-sizes=1,4"]}},
            "w8a8": {"256": {"decoder": ["--torq-batch-sizes=1,8"]}},
        }},
    }
    monkeypatch.setattr(exporter, "_compile_flags_entry", lambda *_: entry)
    exporter.export_onnx(validate=False, cleanup=False)
    exporter.dynamic_quantize_models(skip=[skip])
    snapshot = json.loads((exporter._quantize_dir / COMPILE_FLAGS_FILE).read_text())
    assert snapshot["components"][skip] == ["--common"]
    exporter.export_torq()

    decoder, other = calls
    assert decoder[-1] == f"--torq-batch-sizes={sizes}"
    assert ("--int8" in decoder) == (skip != "body")
    assert other == (["--common", "--int8"] if skip == "body" else ["--common"])


def test_export_torq_selects_flags_for_compiler_version(tmp_path, monkeypatch):
    """A per-version flag file resolves against the compiling compiler."""
    calls = _fake_compile(monkeypatch)
    path = tmp_path / "model" / COMPILE_FLAGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "2.2.0": {"common": ["--v220"]},
        "2.2.1": {"common": ["--v221"], "dynamic_quantize": ["--b"]},
    }, indent=2) + "\n")
    for compiler_version, expected in (("2.2.0", ["--v220"]), ("2.2.1", ["--v221"])):
        monkeypatch.setattr(me, "get_iree_version", lambda compiler_path=None: compiler_version)
        exporter = _exporter(tmp_path)
        exporter._compile_flags_file = lambda: path
        exporter.export_torq()
        assert calls[-1] == expected

    # Quantized: the dynamic_quantize group of the matching version is added.
    monkeypatch.setattr(me, "get_iree_version", lambda compiler_path=None: "2.2.1")
    exporter = _exporter(tmp_path, dynamic_quantize=True)
    exporter._compile_flags_file = lambda: path
    exporter.dynamic_quantize_models()
    exporter.export_torq()
    assert calls[-1] == ["--v221", "--b"]


def test_compile_driver_loads_flags_from_model_dir(tmp_path, monkeypatch):
    """Standalone `python -m torq.utils.compile <dir>/model.onnx` picks the up
    variant dir's recorded flags; explicit --compile-flags come after (win)."""
    import torq.utils.compile as tc

    model_dir = tmp_path / "variant"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"")
    (model_dir / COMPILE_FLAGS_FILE).write_text(json.dumps({"flags": ["--a"]}))

    compile_calls = []

    def fake_export_onnx_to_mlir(model, mlir, **kwargs):
        pass

    def fake_compile(mlir, out, target, compile_args, *args):
        compile_calls.append(list(compile_args))

    monkeypatch.setattr(tc, "export_onnx_to_mlir", fake_export_onnx_to_mlir)
    monkeypatch.setattr(tc, "compile_mlir_for_vm", fake_compile)
    monkeypatch.chdir(tmp_path)

    import sys
    monkeypatch.setattr(sys, "argv", ["compile.py", str(model_dir / "model.onnx")])
    tc.main()
    assert compile_calls == [["--a"]]

    monkeypatch.setattr(sys, "argv", ["compile.py", str(model_dir / "model.onnx"),
                                      "--compile-flags", "--a", "--user"])
    tc.main()
    assert compile_calls[1] == ["--a", "--a", "--user"]


def test_compile_rejects_tflite_before_creating_output_directory(tmp_path, monkeypatch, capsys):
    import sys

    import torq.utils.compile as tc

    model = tmp_path / "model.tflite"
    model.touch()
    output = tmp_path / "compiled"
    with pytest.raises(ValueError, match=r"Unsupported model type '\.tflite'"):
        tc.export_torq(model, output)

    monkeypatch.setattr(sys, "argv", ["compile.py", str(model), "-o", str(output / "model.vmfb")])
    with pytest.raises(SystemExit) as error:
        tc.main()
    assert error.value.code == 2
    assert "Unsupported model type '.tflite'" in capsys.readouterr().err
    assert not output.exists()


def test_explicit_compiler_pin_compiles_with_the_binary(monkeypatch, tmp_path):
    """--compiler-path / TORQ_COMPILER_PATH pin the compiler that actually
    compiles: the Python API (which always uses its own bundled compiler) is
    bypassed, so preflight, version checks and compilation resolve to the
    same binary."""
    import torq.utils.compile as tc

    api_calls, bin_calls = [], []

    class FakeAPI:
        def compile_file(self, *a, **k):
            api_calls.append(a)
            return b""

    monkeypatch.setattr(tc, "TORQ_C_PYAPI", True)
    monkeypatch.setattr(tc, "torq_c", FakeAPI())
    monkeypatch.setattr(tc.subprocess, "check_output", lambda cmd, **k: bin_calls.append(cmd))
    mlir, out = tmp_path / "model.mlir", tmp_path / "model.vmfb"

    # No pin: the Python API compiles, as before.
    tc.compile_mlir_for_vm(mlir, out)
    assert len(api_calls) == 1 and not bin_calls

    # Explicit pin: the binary compiles, with the flags.
    tc.compile_mlir_for_vm(mlir, out, compiler_path="/opt/torq-compile", compiler_args=["--a"])
    assert len(api_calls) == 1
    assert bin_calls[-1][:4] == ["/opt/torq-compile", str(mlir), "-o", str(out)]
    assert "--a" in bin_calls[-1]

    # Env pin: same.
    monkeypatch.setenv("TORQ_COMPILER_PATH", "/env/torq-compile")
    tc.compile_mlir_for_vm(mlir, out)
    assert len(api_calls) == 1 and bin_calls[-1][0] == "/env/torq-compile"
