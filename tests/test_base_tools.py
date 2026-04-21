import subprocess
from pathlib import Path

import jarvis.tools.base as base_module
from jarvis.tools.base import run_command, terminate_all_running_commands


class _FakePopen:
    instances: list["_FakePopen"] = []

    def __init__(self, argv, **kwargs):  # type: ignore[no-untyped-def]
        self.argv = list(argv)
        self.kwargs = kwargs
        self.returncode: int | None = 0
        self._communicate_input = None
        self._terminated = False
        self._killed = False
        _FakePopen.instances.append(self)

    def communicate(self, input=None, timeout=None):  # type: ignore[no-untyped-def]
        self._communicate_input = input
        return ("", "")

    def poll(self):  # type: ignore[no-untyped-def]
        return None if self.returncode is None else self.returncode

    def terminate(self):  # type: ignore[no-untyped-def]
        self._terminated = True
        self.returncode = -15

    def wait(self, timeout=None):  # type: ignore[no-untyped-def]
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.argv, timeout or 0)
        return self.returncode

    def kill(self):  # type: ignore[no-untyped-def]
        self._killed = True
        self.returncode = -9


def test_run_command_injects_sudo_password_flags(monkeypatch, tmp_path: Path) -> None:
    _FakePopen.instances.clear()
    monkeypatch.setattr(base_module.subprocess, "Popen", _FakePopen)

    run_command(["sudo", "apt-get", "update"], cwd=tmp_path, timeout=10.0, sudo_password="topsecret")

    process = _FakePopen.instances[-1]
    assert process.argv == ["sudo", "-S", "-p", "", "apt-get", "update"]
    assert process._communicate_input == "topsecret\n"


def test_run_command_uses_non_interactive_sudo_without_password(monkeypatch, tmp_path: Path) -> None:
    _FakePopen.instances.clear()
    monkeypatch.setattr(base_module.subprocess, "Popen", _FakePopen)

    run_command(["sudo", "apt-get", "update"], cwd=tmp_path, timeout=10.0)

    process = _FakePopen.instances[-1]
    assert process.argv == ["sudo", "-n", "apt-get", "update"]
    assert process._communicate_input is None


def test_terminate_all_running_commands_stops_registered_processes(monkeypatch) -> None:
    class _RunningPopen(_FakePopen):
        def __init__(self, argv, **kwargs):  # type: ignore[no-untyped-def]
            super().__init__(argv, **kwargs)
            self.returncode = None

    _RunningPopen.instances.clear()
    monkeypatch.setattr(base_module.subprocess, "Popen", _RunningPopen)

    run_command(["echo", "hola"], timeout=10.0)
    process = _RunningPopen.instances[-1]
    # Simula ejecución en curso para probar la terminación global.
    process.returncode = None
    with base_module._RUNNING_COMMANDS_LOCK:
        base_module._RUNNING_COMMANDS.add(process)

    stopped = terminate_all_running_commands()

    assert stopped >= 1
    assert process._terminated is True
    with base_module._RUNNING_COMMANDS_LOCK:
        base_module._RUNNING_COMMANDS.discard(process)
