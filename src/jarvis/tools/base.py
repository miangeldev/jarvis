from __future__ import annotations

import shlex
import subprocess
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.config.models import AppConfig
from jarvis.core.models import RiskLevel


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    risk_level: RiskLevel
    arg_help: dict[str, str] = field(default_factory=dict)
    path_fields: tuple[str, ...] = ()
    write_fields: tuple[str, ...] = ()
    always_confirm: bool = False


@dataclass(slots=True)
class ToolRuntime:
    cwd: Path
    config: AppConfig
    sudo_password: str | None = field(default=None, repr=False)


@dataclass(slots=True)
class ToolResult:
    success: bool
    summary: str
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    data: dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    spec: ToolSpec

    @abstractmethod
    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        raise NotImplementedError


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def manifest(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.spec.name,
                "description": tool.spec.description,
                "risk_level": tool.spec.risk_level.value,
                "arg_help": tool.spec.arg_help,
            }
            for tool in self._tools.values()
        ]

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)


def resolve_path(raw_path: str | Path, cwd: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def format_command(argv: list[str]) -> str:
    return shlex.join(argv)


_RUNNING_COMMANDS_LOCK = threading.Lock()
_RUNNING_COMMANDS: set[subprocess.Popen[str]] = set()


def _track_command(process: subprocess.Popen[str]) -> None:
    with _RUNNING_COMMANDS_LOCK:
        _RUNNING_COMMANDS.add(process)


def _untrack_command(process: subprocess.Popen[str]) -> None:
    with _RUNNING_COMMANDS_LOCK:
        _RUNNING_COMMANDS.discard(process)


def terminate_all_running_commands() -> int:
    with _RUNNING_COMMANDS_LOCK:
        running = [process for process in _RUNNING_COMMANDS if process.poll() is None]

    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(timeout=0.4)
        except subprocess.TimeoutExpired:
            process.kill()
    return len(running)


def run_command(
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 30.0,
    sudo_password: str | None = None,
) -> subprocess.CompletedProcess[str]:
    effective_argv = list(argv)
    command_input: str | None = None
    if effective_argv and effective_argv[0] == "sudo":
        if sudo_password:
            has_password_mode = any(arg == "-S" or str(arg).startswith("-S") for arg in effective_argv[1:])
            if not has_password_mode:
                effective_argv = ["sudo", "-S", "-p", "", *effective_argv[1:]]
            command_input = f"{sudo_password}\n"
        else:
            has_non_interactive = any(arg == "-n" or str(arg).startswith("-n") for arg in effective_argv[1:])
            has_password_mode = any(arg == "-S" or str(arg).startswith("-S") for arg in effective_argv[1:])
            if not has_non_interactive and not has_password_mode:
                effective_argv = ["sudo", "-n", *effective_argv[1:]]

    process = subprocess.Popen(
        effective_argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE if command_input is not None else None,
        text=True,
    )
    _track_command(process)
    try:
        stdout, stderr = process.communicate(input=command_input, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(effective_argv, timeout, output=stdout, stderr=stderr) from exc
    finally:
        _untrack_command(process)
    return subprocess.CompletedProcess(
        effective_argv,
        process.returncode if process.returncode is not None else 1,
        stdout,
        stderr,
    )


def require_str(args: dict[str, Any], key: str, default: str | None = None) -> str:
    value = args.get(key, default)
    if value is None or not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing string argument: {key}")
    return value


def require_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    return bool(args.get(key, default))


def require_int(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer argument: {key}") from exc


def require_list_of_str(args: dict[str, Any], key: str) -> list[str]:
    value = args.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Missing list[str] argument: {key}")
    return value
