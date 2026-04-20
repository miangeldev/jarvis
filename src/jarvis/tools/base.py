from __future__ import annotations

import shlex
import subprocess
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

    return subprocess.run(
        effective_argv,
        cwd=cwd,
        capture_output=True,
        text=True,
        input=command_input,
        timeout=timeout,
        check=False,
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
