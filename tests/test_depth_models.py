from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

from horus import accelerator
from horus.autonomy import depth_models
from horus.autonomy.depth_models import (
    DA3_MAX_DEPTH_M,
    DA3_MIN_DEPTH_M,
    DEPTH_MODEL_DIRNAME,
    DEPTH_MODEL_ID,
    canonical_to_metric_depth,
    check_depth_available,
    depth_model_files_ready,
    focal_px_from_hfov,
    load_depth_model_offline,
    predict_depth_meters,
    resize_metric_depth,
    resolve_depth_model_path,
    select_torch_device,
    select_torch_dtype,
    sky_mask_from_prediction,
)
from horus.autonomy.local_models import ensure_depth_package, setup_autonomy_models
from horus.autonomy.models import check_autonomy_model_files, check_autonomy_readiness
from horus.autonomy.vision_engine import (
    compute_advisory_corridor_depth,
    estimate_clearance_m,
    sample_mask_depth,
)


def _write_depth_snapshot(root: Path) -> Path:
    model_dir = root / DEPTH_MODEL_DIRNAME
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"safetensors")
    return model_dir


def _write_sam2_snapshot(root: Path, name: str = "sam2.1-hiera-small") -> Path:
    model_dir = root / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"safetensors")
    return model_dir


def test_depth_paths_and_file_readiness(tmp_path: Path) -> None:
    assert resolve_depth_model_path(tmp_path) == tmp_path / "da3metric-large"
    assert not depth_model_files_ready(tmp_path / "da3metric-large")

    model_dir = _write_depth_snapshot(tmp_path)
    assert resolve_depth_model_path(tmp_path) == model_dir
    assert depth_model_files_ready(model_dir)
    assert not depth_model_files_ready(tmp_path / "missing")


def test_device_and_dtype_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator, "_BACKENDS_CONFIGURED", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "mps_available", lambda: False)
    assert select_torch_device() == torch.device("cpu")
    assert select_torch_device("cpu") == torch.device("cpu")
    assert select_torch_dtype(torch.device("cpu")) == torch.float32

    monkeypatch.setattr(accelerator, "mps_available", lambda: True)
    assert select_torch_device() == torch.device("mps")
    assert select_torch_dtype(torch.device("mps")) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (8, 0))
    assert select_torch_device("cuda") == torch.device("cuda")
    assert select_torch_dtype(torch.device("cuda")) == torch.bfloat16
    assert select_torch_dtype("cuda:1") == torch.bfloat16
    # Turing reports bf16 support but emulates it, so it must use float16.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    assert select_torch_dtype(torch.device("cuda")) == torch.float16
    assert select_torch_dtype("cuda:1") == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (8, 0))
    assert select_torch_dtype(torch.device("cuda")) == torch.float16
    assert select_torch_dtype("cuda:1") == torch.float16


def test_metric_conversion_matches_the_da3_focal_formula() -> None:
    assert focal_px_from_hfov(90.0, 640) == pytest.approx(320.0)
    canonical = np.ones((4, 5), dtype=np.float32)
    depth_m = canonical_to_metric_depth(canonical, 90.0)
    assert depth_m.shape == (4, 5)
    assert depth_m[0, 0] == pytest.approx((0.5 * 5 / math.tan(math.radians(90.0) / 2.0)) / 300.0)


def test_builtin_camera_hfov_matches_the_scene_fovy() -> None:
    # The built-in MuJoCo drone camera renders 640x480 at fovy 85 degrees; DA3
    # metric conversion must use the matching horizontal FOV, not a rounded
    # or real-camera default.
    from horus.world.scenes import DRONE_CAMERA_HFOV_DEG

    expected = math.degrees(
        2.0 * math.atan(math.tan(math.radians(85.0) / 2.0) * 640 / 480)
    )
    assert DRONE_CAMERA_HFOV_DEG == pytest.approx(expected)
    assert DRONE_CAMERA_HFOV_DEG == pytest.approx(101.4006, abs=1e-3)


def test_sky_mask_accepts_bool_and_thresholded_float() -> None:
    assert sky_mask_from_prediction(None) is None
    bool_mask = np.array([[[False, True], [True, False]]])
    parsed = sky_mask_from_prediction(bool_mask)
    assert parsed is not None and parsed.dtype == np.bool_
    assert parsed.tolist() == [[False, True], [True, False]]

    float_mask = np.array([[0.2, 0.5], [0.8, 0.0]], dtype=np.float32)
    parsed = sky_mask_from_prediction(float_mask)
    assert parsed is not None
    assert parsed.tolist() == [[False, True], [True, False]]


def test_resize_metric_depth_keeps_no_nan_and_marks_sky() -> None:
    depth = np.array(
        [[1.0, 2.0, np.inf], [3.0, np.inf, 4.0], [5.0, 6.0, 7.0]], dtype=np.float32
    )
    sky = np.array(
        [[False, False, True], [False, True, False], [False, False, False]]
    )
    resized = resize_metric_depth(depth, sky, (9, 6))
    assert resized.shape == (6, 9)
    assert not np.isnan(resized).any()
    finite = resized[np.isfinite(resized)]
    assert finite.size > 0 and (finite > 0.0).all()
    assert np.isinf(resized[0:2, 6:9]).all()


def test_predict_depth_meters_returns_source_resolution_metric_map() -> None:
    class _Prediction:
        depth = np.array([[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]], dtype=np.float32)
        sky = np.array([[[True, False, False], [False, False, False], [False, False, False]]])

    class _Model:
        def inference(self, images, **kwargs):
            assert len(images) == 1
            assert kwargs["process_res"] == 504
            assert kwargs["process_res_method"] == "upper_bound_resize"
            return _Prediction()

    bgr = np.zeros((12, 16, 3), dtype=np.uint8)
    prediction = predict_depth_meters(
        _Model(),
        bgr,
        hfov_deg=90.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert prediction.depth_m.shape == (12, 16)
    assert prediction.is_metric is True
    assert prediction.model_id == DEPTH_MODEL_ID
    assert not np.isnan(prediction.depth_m).any()
    assert np.isinf(prediction.depth_m[0:4, 0:6]).all()
    finite = prediction.depth_m[np.isfinite(prediction.depth_m)]
    assert finite.size > 0
    assert (finite > 0.0).all()


def test_load_depth_model_offline_uses_local_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = _write_depth_snapshot(tmp_path)
    calls: dict[str, object] = {}

    class _FakeModel:
        def __init__(self) -> None:
            self.device = None
            self.dtype = None
            self.eval_called = False

        def to(self, *args, **kwargs):
            if "device" in kwargs:
                self.device = kwargs["device"]
            if "dtype" in kwargs:
                self.dtype = kwargs["dtype"]
            return self

        def eval(self):
            self.eval_called = True
            return self

    class _DepthAnything3:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["path"] = path
            calls["kwargs"] = kwargs
            return _FakeModel()

    package = types.ModuleType("depth_anything_3")
    api = types.ModuleType("depth_anything_3.api")
    api.DepthAnything3 = _DepthAnything3
    package.api = api
    monkeypatch.setitem(sys.modules, "depth_anything_3", package)
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", api)

    model = load_depth_model_offline(
        model_dir,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert calls["path"] == str(model_dir)
    assert model.device == torch.device("cpu")
    assert model.dtype is None
    assert model.eval_called is True


def test_check_depth_available_reports_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "depth_anything_3", None)
    ok, detail = check_depth_available()
    assert ok is False
    assert "depth-anything-3" in detail


def test_setup_downloads_da3_snapshot_into_da3metric_large(tmp_path: Path) -> None:
    calls: list[str] = []

    def _fake_snapshot(repo_id: str, local_dir: str) -> str:
        calls.append(repo_id)
        directory = Path(local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").write_bytes(b"safetensors")
        return local_dir

    first = setup_autonomy_models(models_root=tmp_path, hf_snapshot_fn=_fake_snapshot)
    assert calls == ["facebook/sam2.1-hiera-small", DEPTH_MODEL_ID]
    assert DEPTH_MODEL_DIRNAME in first["downloaded"]
    assert (tmp_path / DEPTH_MODEL_DIRNAME / "model.safetensors").is_file()

    calls.clear()
    second = setup_autonomy_models(models_root=tmp_path, hf_snapshot_fn=_fake_snapshot)
    assert calls == []
    assert second["downloaded"] == []
    assert set(second["skipped"]) == {"sam2.1-hiera-small", DEPTH_MODEL_DIRNAME}


def test_ensure_depth_package_skips_when_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "horus.autonomy.local_models.depth_package_ready",
        lambda: (True, "depth-anything-3 ready"),
    )
    calls: list[list[str]] = []

    result = ensure_depth_package(runner=lambda command, **_kw: calls.append(command))

    assert result["ok"] is True
    assert result["action"] == "none"
    assert calls == []


def test_ensure_depth_package_installs_minimal_deps_and_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = iter([(False, "missing"), (True, "depth-anything-3 ready")])
    monkeypatch.setattr(
        "horus.autonomy.local_models.depth_package_ready",
        lambda: next(states),
    )
    calls: list[list[str]] = []

    class _Completed:
        returncode = 0

    def _runner(command: list[str], **_kw) -> _Completed:
        calls.append(command)
        return _Completed()

    result = ensure_depth_package(runner=_runner)

    assert result["ok"] is True
    assert result["action"] == "installed"
    assert len(calls) == 2
    assert "--no-deps" in calls[1]
    assert "depth-anything-3" in calls[1][-1]
    assert "numpy<2" in calls[0]


def test_model_file_checks_and_readiness_report_depth_and_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_sam2_snapshot(tmp_path)
    _write_depth_snapshot(tmp_path)

    files = check_autonomy_model_files(tmp_path)
    assert set(files) == {"sam2", "depth"}
    assert files["sam2"]["available"] is True
    assert files["depth"]["available"] is True

    monkeypatch.setattr("horus.autonomy.models.check_sam2_available", lambda: (True, "sam2 ready"))
    monkeypatch.setattr(
        "horus.autonomy.depth_models.check_depth_available",
        lambda: (True, "depth-anything-3 ready"),
    )
    monkeypatch.setattr(
        "horus.autonomy.models.accelerator_info",
        lambda: {
            "device": "cpu",
            "device_type": "cpu",
            "dtype": "float32",
            "torch_version": "2.8.0",
            "torch_cuda_version": None,
            "cuda_available": False,
            "mps_available": False,
            "gpu_name": None,
            "gpu_total_mb": None,
            "driver_version": None,
            "driver_cuda_version": None,
            "nvidia_gpu_detected": False,
        },
    )
    readiness = check_autonomy_readiness(tmp_path)
    ids = {item["id"] for item in readiness["items"]}
    assert ids == {"torch_device", "sam2", "depth"}
    assert readiness["ready"] is True


def test_sky_and_non_finite_pixels_are_excluded_from_control_sampling() -> None:
    depth = np.full((40, 40), np.inf, dtype=np.float32)
    depth[10:30, 10:30] = 2.0
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True

    assert sample_mask_depth(depth, mask) == pytest.approx(2.0)
    assert compute_advisory_corridor_depth(depth) == pytest.approx(2.0)
    assert estimate_clearance_m(depth) == pytest.approx(2.0)

    all_sky = np.full((40, 40), np.inf, dtype=np.float32)
    assert sample_mask_depth(all_sky, mask) is None
    assert compute_advisory_corridor_depth(all_sky) is None
    assert estimate_clearance_m(all_sky) is None


def test_no_legacy_depth_environment_switching_remains() -> None:
    from horus.autonomy.vision_engine import VisionEngine

    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    assert not hasattr(engine, "environment_mode")
    assert not hasattr(engine, "set_environment_mode")
    assert not hasattr(engine, "_depth_models")
    assert DA3_MIN_DEPTH_M == 0.5
    assert DA3_MAX_DEPTH_M == 20.0
