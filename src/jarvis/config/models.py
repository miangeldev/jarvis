from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def _default_allowed_directories() -> list[Path]:
    return [Path.home(), Path.cwd()]


def _default_protected_directories() -> list[Path]:
    return [Path("/etc"), Path("/usr"), Path("/boot"), Path("/var/lib")]


@dataclass(slots=True)
class AppConfig:
    provider: str = "openai-compatible"
    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4.1-mini"
    timeout: float = 30.0
    verbose: bool = False
    color: bool = True
    confirm_safe_actions: bool = False
    paranoia_mode: bool = False
    json_mode: bool = False
    shell: str = "/bin/bash"
    history_dir: Path = field(
        default_factory=lambda: Path.home() / ".local" / "share" / "jarvis" / "history"
    )
    allowed_directories: list[Path] = field(default_factory=_default_allowed_directories)
    protected_directories: list[Path] = field(default_factory=_default_protected_directories)
    command_allowlist: list[str] = field(default_factory=list)
    command_denylist: list[str] = field(
        default_factory=lambda: ["rm", "mkfs", "dd", "shutdown", "reboot"]
    )

