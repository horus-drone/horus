from __future__ import annotations

import json

import pytest

from horus import cli


def test_cli_doctor_json(capsys) -> None:
    rc = cli.main(["doctor", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert "python" in data and "assets" in data and "mujoco" in data


def test_cli_setup_check_returns_status(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HORUS_ASSETS_DIR", str(tmp_path))
    monkeypatch.delenv("HORUS_SITL_BIN", raising=False)
    monkeypatch.delenv("HORUS_YOLO_MODEL", raising=False)
    monkeypatch.delenv("HORUS_REID_MODEL", raising=False)
    monkeypatch.setattr(
        "horus.accelerator.accelerator_info",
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
    monkeypatch.setattr(
        "horus.autonomy.local_models.depth_package_ready",
        lambda: (False, "depth-anything-3 is not installed"),
    )
    rc = cli.main(["setup", "--check"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "[MISSING]" in out


def test_cli_legacy_flags_dispatch_to_tui(monkeypatch) -> None:
    called: list[list[str]] = []

    def fake_repl(argv=None):
        called.append(list(argv or []))

    monkeypatch.setattr("horus.repl.app.main", fake_repl)
    rc = cli.main(["--server-url", "http://127.0.0.1:8000/mcp"])
    assert rc == 0
    assert called == [["--server-url", "http://127.0.0.1:8000/mcp"]]


def test_cli_help_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "studio" in out
    assert "logs" in out


def test_cli_doctor_human_output(capsys, monkeypatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    rc = cli.main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "HORUS Doctor" in out
    assert "MuJoCo GL" in out


def test_cli_logs_help_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["logs", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--service" in out
    assert "--follow" in out


def test_cli_studio_accepts_lan_flag() -> None:
    args = cli._build_parser().parse_args(["studio", "--phone", "--lan", "--no-browser"])
    assert args.command == "studio"
    assert args.phone is True
    assert args.lan is True
    assert args.no_browser is True


def test_cli_studio_accepts_no_auto_setup_flag() -> None:
    args = cli._build_parser().parse_args(["studio", "--no-auto-setup"])
    assert args.command == "studio"
    assert args.no_auto_setup is True


def test_maybe_auto_setup_downloads_when_missing(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    calls: list[bool] = []
    missing = {
        "sitl": AssetStatus("sitl", False, None, "missing", False, "missing"),
        "yolov8n": AssetStatus("yolov8n", True, None, "cache", True, "ok"),
        "reid": AssetStatus("reid", False, None, "missing", False, "optional", optional=True),
    }
    monkeypatch.delenv("HORUS_SKIP_SETUP", raising=False)
    monkeypatch.setattr(cli, "check_assets", lambda: missing)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: True)
    monkeypatch.setattr(cli, "_depth_package_ready", lambda: True)
    monkeypatch.setattr(cli, "_download_assets_with_progress", lambda: calls.append(True) or missing)

    args = cli._build_parser().parse_args(["studio"])
    cli._maybe_auto_setup_for_studio(args)
    assert calls == [True]


def test_maybe_auto_setup_skips_when_ready_or_opted_out(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    calls: list[bool] = []
    model_calls: list[str] = []
    ready = {
        "sitl": AssetStatus("sitl", True, None, "cache", True, "ok"),
        "yolov8n": AssetStatus("yolov8n", True, None, "cache", True, "ok"),
        "reid": AssetStatus("reid", False, None, "missing", False, "optional", optional=True),
    }
    missing = {
        "sitl": AssetStatus("sitl", False, None, "missing", False, "missing"),
        "yolov8n": AssetStatus("yolov8n", False, None, "missing", False, "missing"),
        "reid": AssetStatus("reid", False, None, "missing", False, "optional", optional=True),
    }
    monkeypatch.setattr(cli, "_download_assets_with_progress", lambda: calls.append(True) or ready)
    monkeypatch.setattr(
        cli,
        "_download_autonomy_models_with_progress",
        lambda *, sam2_size="sam2.1-hiera-small": model_calls.append(sam2_size) or {},
    )

    monkeypatch.setattr(cli, "check_assets", lambda: ready)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: True)
    monkeypatch.setattr(cli, "_depth_package_ready", lambda: True)
    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio"]))
    assert calls == []
    assert model_calls == []

    monkeypatch.setattr(cli, "check_assets", lambda: missing)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: False)
    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio", "--no-auto-setup"]))
    assert calls == []
    assert model_calls == []

    monkeypatch.setenv("HORUS_SKIP_SETUP", "1")
    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio"]))
    assert calls == []
    assert model_calls == []


def test_maybe_auto_setup_ignores_download_failure(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    missing = {
        "sitl": AssetStatus("sitl", False, None, "missing", False, "missing"),
        "yolov8n": AssetStatus("yolov8n", False, None, "missing", False, "missing"),
    }
    monkeypatch.delenv("HORUS_SKIP_SETUP", raising=False)
    monkeypatch.setattr(cli, "check_assets", lambda: missing)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: False)

    def fail() -> dict[str, AssetStatus]:
        raise RuntimeError("offline")

    def fail_models(**_kw) -> dict:
        raise RuntimeError("offline")

    monkeypatch.setattr(cli, "_download_assets_with_progress", fail)
    monkeypatch.setattr(cli, "_download_autonomy_models_with_progress", fail_models)
    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio"]))


def test_maybe_auto_setup_downloads_missing_autonomy_models_automatically(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    ready = {
        "sitl": AssetStatus("sitl", True, None, "cache", True, "ok"),
        "yolov8n": AssetStatus("yolov8n", True, None, "cache", True, "ok"),
    }
    asset_calls: list[bool] = []
    model_calls: list[str] = []
    monkeypatch.delenv("HORUS_SKIP_SETUP", raising=False)
    monkeypatch.setattr(cli, "check_assets", lambda: ready)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: False)
    monkeypatch.setattr(cli, "_configured_sam2_size", lambda: "sam2.1-hiera-small")
    monkeypatch.setattr(cli, "_download_assets_with_progress", lambda: asset_calls.append(True) or ready)
    monkeypatch.setattr(
        cli,
        "_download_autonomy_models_with_progress",
        lambda *, sam2_size="sam2.1-hiera-small": model_calls.append(sam2_size) or {},
    )

    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio"]))
    assert asset_calls == []
    assert model_calls == ["sam2.1-hiera-small"]


def test_maybe_auto_setup_installs_missing_depth_package(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    ready = {
        "sitl": AssetStatus("sitl", True, None, "cache", True, "ok"),
        "yolov8n": AssetStatus("yolov8n", True, None, "cache", True, "ok"),
    }
    model_calls: list[str] = []
    monkeypatch.delenv("HORUS_SKIP_SETUP", raising=False)
    monkeypatch.setattr(cli, "check_assets", lambda: ready)
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: True)
    monkeypatch.setattr(cli, "_depth_package_ready", lambda: False)
    monkeypatch.setattr(cli, "_configured_sam2_size", lambda: "sam2.1-hiera-small")
    monkeypatch.setattr(
        cli,
        "_download_autonomy_models_with_progress",
        lambda *, sam2_size="sam2.1-hiera-small": model_calls.append(sam2_size) or {},
    )

    cli._maybe_auto_setup_for_studio(cli._build_parser().parse_args(["studio"]))
    assert model_calls == ["sam2.1-hiera-small"]


def test_download_autonomy_models_also_ensures_depth_package(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "horus.autonomy.local_models.setup_autonomy_models",
        lambda **_kw: {"models_dir": "/tmp/models", "downloaded": [], "skipped": []},
    )
    monkeypatch.setattr(
        "horus.autonomy.local_models.ensure_depth_package",
        lambda **_kw: calls.append("package") or {
            "ok": True,
            "action": "none",
            "detail": "depth-anything-3 ready",
        },
    )

    result = cli._download_autonomy_models_with_progress()

    assert calls == ["package"]
    assert result["depth_package"]["ok"] is True


def test_horus_setup_default_downloads_assets_and_vision_models(monkeypatch) -> None:
    from horus.bootstrap import AssetStatus

    ready = {
        "sitl": AssetStatus("sitl", True, None, "cache", True, "ok"),
        "yolov8n": AssetStatus("yolov8n", True, None, "cache", True, "ok"),
    }
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(cli, "_download_assets_with_progress", lambda: calls.append(("assets", None)) or ready)
    monkeypatch.setattr(
        cli,
        "_download_autonomy_models_with_progress",
        lambda *, sam2_size="sam2.1-hiera-small": calls.append(("vision", sam2_size)) or {},
    )
    monkeypatch.setattr(
        cli,
        "_ensure_torch_runtime",
        lambda: {"ok": True, "action": "none", "detail": "CUDA ready"},
    )
    monkeypatch.setattr(cli, "autonomy_models_ready", lambda **_kw: True)

    rc = cli.main(["setup"])
    assert rc == 0
    assert calls == [("assets", None), ("vision", "sam2.1-hiera-small")]

    calls.clear()
    rc_skip = cli.main(["setup", "--skip-vision-models"])
    assert rc_skip == 0
    assert calls == [("assets", None)]
