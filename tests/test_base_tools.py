import subprocess
from pathlib import Path

import jarvis.tools.base as base_module
from jarvis.tools.base import run_command


def test_run_command_injects_sudo_password_flags(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        captured["argv"] = list(argv)
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(base_module.subprocess, "run", fake_run)

    run_command(["sudo", "apt-get", "update"], cwd=tmp_path, timeout=10.0, sudo_password="topsecret")

    assert captured["argv"] == ["sudo", "-S", "-p", "", "apt-get", "update"]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs.get("input") == "topsecret\n"


def test_run_command_uses_non_interactive_sudo_without_password(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        captured["argv"] = list(argv)
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(argv, 1, "", "sudo: a password is required")

    monkeypatch.setattr(base_module.subprocess, "run", fake_run)

    run_command(["sudo", "apt-get", "update"], cwd=tmp_path, timeout=10.0)

    assert captured["argv"] == ["sudo", "-n", "apt-get", "update"]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs.get("input") is None
