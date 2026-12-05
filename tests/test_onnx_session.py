"""Offline checks for ONNX Runtime provider selection and CPU fallback."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Iterable

import pytest

from horus.perception.onnx_session import load_onnx_session


def _install_fake_onnxruntime(
    monkeypatch: pytest.MonkeyPatch,
    available: Iterable[str],
    *,
    failing: Iterable[str] = (),
) -> list[list[str]]:
    calls: list[list[str]] = []
    failing_set = set(failing)

    class _SessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

    class _InferenceSession:
        def __init__(self, model_path: str, sess_options=None, providers=None) -> None:
            del model_path, sess_options
            selected = list(providers or [])
            calls.append(selected)
            if failing_set.intersection(selected):
                raise RuntimeError(f"provider failed: {selected}")
            self._inputs = [SimpleNamespace(name="images")]

        def get_inputs(self):
            return self._inputs

    fake = ModuleType("onnxruntime")
    fake.SessionOptions = _SessionOptions
    fake.get_available_providers = lambda: list(available)
    fake.InferenceSession = _InferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return calls


def test_onnx_session_falls_through_failed_accelerators(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_onnxruntime(
        monkeypatch,
        ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
        failing=("TensorrtExecutionProvider",),
    )

    _, input_name = load_onnx_session(
        "model.onnx",
        purpose="test",
        intra_op_num_threads=1,
        inter_op_num_threads=1,
    )

    assert input_name == "images"
    assert calls == [["TensorrtExecutionProvider"], ["CUDAExecutionProvider"]]


def test_onnx_session_uses_cpu_after_all_accelerators_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_onnxruntime(
        monkeypatch,
        ("CUDAExecutionProvider", "CPUExecutionProvider"),
        failing=("CUDAExecutionProvider",),
    )

    _, input_name = load_onnx_session(
        "model.onnx",
        purpose="test",
        intra_op_num_threads=1,
        inter_op_num_threads=1,
    )

    assert input_name == "images"
    assert calls == [["CUDAExecutionProvider"], ["CPUExecutionProvider"]]
