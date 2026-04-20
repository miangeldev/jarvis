from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.tools.base import ToolRuntime
from jarvis.tools.development import MarkdownWriteTool, ProjectInspectTool, SetWorkingDirectoryTool


def make_runtime(tmp_path: Path) -> ToolRuntime:
    return ToolRuntime(
        cwd=tmp_path,
        config=AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path]),
    )


def test_project_inspect_tool_detects_python_game_structure(tmp_path) -> None:
    project = tmp_path / "hardest_game"
    (project / "Levels").mkdir(parents=True)
    (project / "sounds").mkdir()
    (project / "main.py").write_text("import pygame\nfrom GameScene import GameScene\n", encoding="utf-8")
    (project / "GameScene.py").write_text("class GameScene:\n    pass\n", encoding="utf-8")
    (project / "level_editor.py").write_text("print('editor')\n", encoding="utf-8")
    (project / "Levels" / "level1.json").write_text('{"name": "one"}\n', encoding="utf-8")
    (project / "requirements.txt").write_text("pygame==2.6.0\npyinstaller>=6\n", encoding="utf-8")

    result = ProjectInspectTool().run({"path": str(project)}, make_runtime(tmp_path))

    assert result.success is True
    assert result.data["project_name"] == "hardest_game"
    assert "Python" in result.data["languages"]
    assert "pygame" in result.data["frameworks"]
    assert "main.py" in result.data["entrypoints"]
    assert "level_editor.py" in result.data["entrypoints"]
    assert result.data["level_files"] == ["Levels/level1.json"]
    assert "sounds" in result.data["asset_directories"]
    assert "Proyecto hardest_game" in result.data["project_brief"]


def test_markdown_write_tool_writes_full_content(tmp_path) -> None:
    project = tmp_path / "demo"
    project.mkdir()
    content = "# Demo\n\n## Features\n\n- Algo útil\n"

    result = MarkdownWriteTool().run(
        {"path": str(project), "filename": "README.md", "content": content, "overwrite": True},
        make_runtime(tmp_path),
    )

    target = project / "README.md"
    assert result.success is True
    assert target.read_text(encoding="utf-8") == content
    assert result.data["written_file"] == str(target)


def test_set_working_directory_tool_returns_new_cwd(tmp_path) -> None:
    project = tmp_path / "repo"
    project.mkdir()

    result = SetWorkingDirectoryTool().run({"path": str(project)}, make_runtime(tmp_path))

    assert result.success is True
    assert result.data["working_directory"] == str(project)
