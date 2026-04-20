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
    assert 'command_allowlist = [' in text
