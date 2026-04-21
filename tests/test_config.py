from pathlib import Path

from jarvis.config.loader import load_config, save_config
from jarvis.config.models import AppConfig


def test_load_config_reads_file_and_env_override(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
provider = "openai-compatible"
model = "demo-model"
allowed_directories = ["~/"]
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("JARVIS_API_KEY", "secret-key")

    config = load_config(config_path)

    assert config.api_key == "secret-key"
    assert config.model == "demo-model"
    assert all(isinstance(path, Path) for path in config.allowed_directories)


def test_save_config_writes_toml(tmp_path) -> None:
    config = AppConfig(
        api_key="abc",
        model="demo",
        lab_mode=True,
        require_confirmation_for_hard_barriers_in_lab_mode=True,
        max_chain_steps=12,
        max_failure_recovery_steps=5,
        max_replans_per_task=9,
        max_alternative_strategies=4,
        max_phase_seconds=300.0,
        max_destructive_steps_per_chain=3,
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path / "allowed"],
        protected_directories=[Path("/etc")],
        command_allowlist=["git", "pytest"],
        command_denylist=["rm"],
    )
    target = tmp_path / "config.toml"

    save_config(config, target)

    text = target.read_text(encoding="utf-8")
    assert 'model = "demo"' in text
    assert 'api_key = "abc"' in text
    assert "lab_mode = true" in text
    assert "require_confirmation_for_hard_barriers_in_lab_mode = true" in text
    assert "max_chain_steps = 12" in text
    assert "max_failure_recovery_steps = 5" in text
    assert "max_replans_per_task = 9" in text
    assert "max_alternative_strategies = 4" in text
    assert "max_phase_seconds = 300.0" in text
    assert "max_destructive_steps_per_chain = 3" in text
    assert 'command_allowlist = [' in text
