from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.tools.base import ToolRuntime
from jarvis.tools.system import GraphicalSessionTool, TimeInfoTool
import jarvis.tools.system as system_module


def test_graphical_session_tool_detects_desktop_and_window_manager(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.delenv("DESKTOP_SESSION", raising=False)
    monkeypatch.delenv("XDG_SESSION_DESKTOP", raising=False)
    monkeypatch.setattr(system_module, "_read_process_names", lambda runtime: {"kwin_wayland", "plasmashell"})
    monkeypatch.setattr(system_module, "_read_loginctl_session", lambda session_id, runtime: {})

    tool = GraphicalSessionTool()
    runtime = ToolRuntime(
        cwd=tmp_path,
        config=AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path]),
    )

    result = tool.run({"focus": "full"}, runtime)

    assert result.success is True
    assert result.data["desktop_environment"] == "KDE Plasma"
    assert result.data["window_manager"] == "KWin"
    assert result.data["session_type"] == "wayland"
    assert "KDE Plasma" in result.summary


def test_time_info_tool_returns_structured_data(tmp_path) -> None:
    tool = TimeInfoTool()
    runtime = ToolRuntime(
        cwd=tmp_path,
        config=AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path]),
    )

    result = tool.run({}, runtime)

    assert result.success is True
    assert "time" in result.data
    assert "date" in result.data
