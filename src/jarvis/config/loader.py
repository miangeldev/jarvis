from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

from jarvis.config.models import AppConfig

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "jarvis" / "config.toml"


def _expand_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _get_bool(mapping: dict[str, Any], key: str, default: bool) -> bool:
    value = mapping.get(key, default)
    return bool(value)


def _get_paths(mapping: dict[str, Any], key: str, fallback: list[Path]) -> list[Path]:
    values = mapping.get(key)
    if values is None:
        return list(fallback)
    return [_expand_path(item) for item in values]


def resolve_config_path(path: Path | None = None) -> Path:
    return _expand_path(path or os.getenv("JARVIS_CONFIG", DEFAULT_CONFIG_PATH))


def load_config(path: Path | None = None) -> AppConfig:
    config_path = resolve_config_path(path)
    data: dict[str, Any] = {}
    if config_path.exists():
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))

    config = AppConfig(
        provider=str(data.get("provider", "openai-compatible")),
        api_key=data.get("api_key") or os.getenv("JARVIS_API_KEY"),
        base_url=str(data.get("base_url", os.getenv("JARVIS_BASE_URL", "https://api.openai.com/v1"))),
        model=str(data.get("model", os.getenv("JARVIS_MODEL", "gpt-4.1-mini"))),
        timeout=float(data.get("timeout", os.getenv("JARVIS_TIMEOUT", 30.0))),
        verbose=_get_bool(data, "verbose", False),
        color=_get_bool(data, "color", True),
        lab_mode=_get_bool(data, "lab_mode", False),
        confirm_safe_actions=_get_bool(data, "confirm_safe_actions", False),
        paranoia_mode=_get_bool(data, "paranoia_mode", False),
        json_mode=_get_bool(data, "json_mode", False),
        require_confirmation_for_hard_barriers_in_lab_mode=_get_bool(
            data, "require_confirmation_for_hard_barriers_in_lab_mode", True
        ),
        shell=str(data.get("shell", "/bin/bash")),
        max_chain_steps=int(data.get("max_chain_steps", 8)),
        max_failure_recovery_steps=int(data.get("max_failure_recovery_steps", 3)),
        max_replans_per_task=int(data.get("max_replans_per_task", 8)),
        max_alternative_strategies=int(data.get("max_alternative_strategies", 4)),
        max_phase_seconds=float(data.get("max_phase_seconds", 240.0)),
        max_destructive_steps_per_chain=int(data.get("max_destructive_steps_per_chain", 2)),
        history_dir=_expand_path(data.get("history_dir", Path.home() / ".local" / "share" / "jarvis" / "history")),
        allowed_directories=_get_paths(data, "allowed_directories", [Path.home(), Path.cwd()]),
        protected_directories=_get_paths(
            data,
            "protected_directories",
            [Path("/etc"), Path("/usr"), Path("/boot"), Path("/var/lib")],
        ),
        command_allowlist=[str(item) for item in data.get("command_allowlist", [])],
        command_denylist=[str(item) for item in data.get("command_denylist", ["rm", "mkfs", "dd", "shutdown", "reboot"])],
    )
    return config


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    config_path = resolve_config_path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(_serialize_config(config), encoding="utf-8")
    return config_path


def _serialize_config(config: AppConfig) -> str:
    lines = [
        f'provider = {json.dumps(config.provider)}',
        f'api_key = {json.dumps(config.api_key or "")}',
        f'base_url = {json.dumps(config.base_url)}',
        f'model = {json.dumps(config.model)}',
        f"timeout = {config.timeout}",
        f"verbose = {_toml_bool(config.verbose)}",
        f"color = {_toml_bool(config.color)}",
        f"lab_mode = {_toml_bool(config.lab_mode)}",
        f"confirm_safe_actions = {_toml_bool(config.confirm_safe_actions)}",
        f"paranoia_mode = {_toml_bool(config.paranoia_mode)}",
        f"json_mode = {_toml_bool(config.json_mode)}",
        (
            "require_confirmation_for_hard_barriers_in_lab_mode = "
            f"{_toml_bool(config.require_confirmation_for_hard_barriers_in_lab_mode)}"
        ),
        f'shell = {json.dumps(config.shell)}',
        f"max_chain_steps = {int(config.max_chain_steps)}",
        f"max_failure_recovery_steps = {int(config.max_failure_recovery_steps)}",
        f"max_replans_per_task = {int(config.max_replans_per_task)}",
        f"max_alternative_strategies = {int(config.max_alternative_strategies)}",
        f"max_phase_seconds = {float(config.max_phase_seconds)}",
        f"max_destructive_steps_per_chain = {int(config.max_destructive_steps_per_chain)}",
        f'history_dir = {json.dumps(str(config.history_dir))}',
        "",
        f"allowed_directories = {_toml_list([str(path) for path in config.allowed_directories])}",
        f"protected_directories = {_toml_list([str(path) for path in config.protected_directories])}",
        f"command_allowlist = {_toml_list(config.command_allowlist)}",
        f"command_denylist = {_toml_list(config.command_denylist)}",
        "",
    ]
    return "\n".join(lines)


def _toml_bool(value: bool) -> str:
    return "true" if value else "false"


def _toml_list(values: list[str]) -> str:
    return "[\n" + "".join(f"  {json.dumps(value)},\n" for value in values) + "]"
