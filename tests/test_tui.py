from pathlib import Path

import pytest
from textual.widgets import Button, Collapsible, TextArea

from jarvis.config.models import AppConfig
from jarvis.core.history import HistoryLogger
from jarvis.core.models import ActionPlan, ExecutionMode, InteractionResult, PreparedAction, RiskLevel, RuntimeOptions
from jarvis.core.orchestrator import Orchestrator
from jarvis.security import SecurityPolicy
from jarvis.tools import build_registry
from jarvis.tui import JarvisTextualApp
from jarvis.tui.app import (
    _consume_duplicate_key_stream,
    _detect_project_root,
    _is_duplicate_paste,
    _looks_like_recent_duplicate_in_value,
    _normalize_pasted_prompt_text,
    _prepared_requires_sudo_password,
    _same_repository_remote,
    _should_suppress_duplicate_key_stream,
)


class StaticPlanner:
    def __init__(self, plan: ActionPlan) -> None:
        self._plan = plan

    def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
        return self._plan


def make_plan(**overrides) -> ActionPlan:
    payload = {
        "intent": "system-info",
        "risk_level": "low",
        "mode": "info",
        "task_complete": True,
        "explanation": "inspect system details",
        "proposed_steps": ["collect local info"],
        "command_preview": None,
        "needs_confirmation": False,
        "selected_tool": "tool_system_info",
        "tool_args": {},
    }
    payload.update(overrides)
    return ActionPlan.from_dict("mensaje", payload)


@pytest.mark.anyio
async def test_textual_app_mounts(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=StaticPlanner(make_plan()),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )
    app = JarvisTextualApp(
        orchestrator,
        config=config,
        config_path=tmp_path / "config.toml",
        cwd=tmp_path,
        assume_yes=False,
        suggest_only=False,
    )

    async with app.run_test() as pilot:
        assert app.query_one("#prompt")
        assert app.query_one("#conversation-log")
        assert app.query_one("#technical-context")
        assert app.query_one("#confirm-hint")
        assert app.query_one("#technical-info", Collapsible).collapsed is True
        assert app.query_one("#conversation-log", TextArea).soft_wrap is False
        app.action_open_config()
        await pilot.pause()
        assert app.screen_stack[-1].query_one("#config-update", Button)
        app._toggle_confirmation(True)
        assert app.query_one("#confirm-bar").display is True
        app._toggle_confirmation(False)
        assert app.query_one("#confirm-bar").display is False


@pytest.mark.anyio
async def test_prompt_confirm_commands_work_without_buttons(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=StaticPlanner(make_plan()),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )
    app = JarvisTextualApp(
        orchestrator,
        config=config,
        config_path=tmp_path / "config.toml",
        cwd=tmp_path,
        assume_yes=False,
        suggest_only=False,
    )

    prepared = PreparedAction(
        plan=make_plan(),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=True,
        warnings=[],
        blocked=False,
        command_preview="echo demo",
    )

    async with app.run_test() as pilot:
        app.pending_prepared = prepared
        app.pending_runtime = RuntimeOptions(cwd=tmp_path)
        calls: list[bool] = []
        app._confirm_pending = lambda confirmed: calls.append(confirmed)  # type: ignore[method-assign]
        prompt = app.query_one("#prompt")
        prompt.value = "/confirm"
        app._submit_prompt()
        assert calls == [True]

        app.pending_prepared = prepared
        app.pending_runtime = RuntimeOptions(cwd=tmp_path)
        prompt.value = "/cancel"
        app._submit_prompt()
        assert calls == [True, False]

        app.pending_prepared = prepared
        app.pending_runtime = RuntimeOptions(cwd=tmp_path)
        app.action_confirm_pending()
        assert calls == [True, False, True]

        app.pending_prepared = prepared
        app.pending_runtime = RuntimeOptions(cwd=tmp_path)
        app.action_cancel_pending()
        assert calls == [True, False, True, False]
        await pilot.pause()


def test_prompt_paste_normalization_keeps_all_lines() -> None:
    assert _normalize_pasted_prompt_text("línea uno\nlínea dos\n\nlínea tres") == "línea uno línea dos línea tres"


def test_prepared_requires_sudo_password_for_package_install() -> None:
    prepared = PreparedAction(
        plan=make_plan(selected_tool="tool_package_install", tool_args={"packages": ["ripgrep"]}),
        effective_risk=RiskLevel.CRITICAL,
        needs_confirmation=True,
        warnings=[],
        blocked=False,
        command_preview="sudo apt-get install -y ripgrep",
    )

    assert _prepared_requires_sudo_password(prepared) is True


def test_prepared_requires_sudo_password_for_run_shell_sudo() -> None:
    prepared = PreparedAction(
        plan=make_plan(selected_tool="tool_run_shell_command", tool_args={"argv": ["sudo", "apt-get", "update"]}),
        effective_risk=RiskLevel.CRITICAL,
        needs_confirmation=True,
        warnings=[],
        blocked=False,
        command_preview="sudo apt-get update",
    )

    assert _prepared_requires_sudo_password(prepared) is True


def test_prepared_requires_sudo_password_false_for_regular_command() -> None:
    prepared = PreparedAction(
        plan=make_plan(selected_tool="tool_run_shell_command", tool_args={"argv": ["ls", "-la"]}),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        blocked=False,
        command_preview="ls -la",
    )

    assert _prepared_requires_sudo_password(prepared) is False


def test_prompt_paste_normalization_dedupes_concatenated_wrapped_url() -> None:
    pasted = (
        "https://www.jornada.com.mx/noticia/2026/04/19/mundo/trump-as\n"
        "https://www.jornada.com.mx/noticia/2026/04/19/mundo/trump-asegura-que-eu-incauto-buque-irani-"
        "en-el-estrecho-de-ormuz-tras-romper-bloqueo qué opinas"
    )
    normalized = _normalize_pasted_prompt_text(pasted)
    assert normalized.startswith("https://www.jornada.com.mx/noticia/2026/04/19/mundo/trump-asegura-que-eu-incauto-buque-irani-")
    assert "trump-ashttps://www.jornada.com.mx" not in normalized


def test_paste_dedup_window_detects_duplicate() -> None:
    assert _is_duplicate_paste(
        previous_text="hola mundo",
        previous_at=10.0,
        candidate_text="hola mundo",
        now=10.2,
        window_seconds=0.35,
    )
    assert not _is_duplicate_paste(
        previous_text="hola mundo",
        previous_at=10.0,
        candidate_text="hola mundo",
        now=10.5,
        window_seconds=0.35,
    )
    assert not _is_duplicate_paste(
        previous_text="hola mundo",
        previous_at=10.0,
        candidate_text="otro texto",
        now=10.1,
        window_seconds=0.35,
    )


def test_recent_value_duplicate_guard() -> None:
    assert _looks_like_recent_duplicate_in_value(
        value="prefijo hola mundo",
        selection_start=len("prefijo hola mundo"),
        candidate_text="hola mundo",
        previous_at=10.0,
        now=10.2,
        window_seconds=2.0,
    )
    assert not _looks_like_recent_duplicate_in_value(
        value="prefijo hola mundo",
        selection_start=len("prefijo hola mundo"),
        candidate_text="hola mundo",
        previous_at=10.0,
        now=13.0,
        window_seconds=2.0,
    )


def test_key_stream_suppression_for_duplicate_paste() -> None:
    stream = "hola mundo"
    assert _should_suppress_duplicate_key_stream(
        character="h",
        now=10.1,
        suppress_until=12.0,
        current_stream=stream,
    )
    stream = _consume_duplicate_key_stream(character="h", stream=stream)
    assert stream == "ola mundo"
    stream = _consume_duplicate_key_stream(character="o", stream=stream)
    assert stream == "la mundo"
    stream = _consume_duplicate_key_stream(character="l", stream=stream)
    stream = _consume_duplicate_key_stream(character="a", stream=stream)
    stream = _consume_duplicate_key_stream(character=" ", stream=stream)
    assert stream == "mundo"
    assert not _should_suppress_duplicate_key_stream(
        character="x",
        now=10.1,
        suppress_until=12.0,
        current_stream=stream,
    )


def test_repository_remote_comparison_handles_https_and_ssh() -> None:
    assert _same_repository_remote(
        "https://github.com/miangeldev/jarvis",
        "git@github.com:miangeldev/jarvis.git",
    )
    assert not _same_repository_remote(
        "https://github.com/miangeldev/jarvis",
        "https://github.com/miangeldev/otro-repo",
    )


def test_detect_project_root_from_nested_file(tmp_path) -> None:
    root = tmp_path / "jarvis"
    nested = root / "src" / "jarvis" / "tui"
    nested.mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    app_file = nested / "app.py"
    app_file.write_text("", encoding="utf-8")

    detected = _detect_project_root(app_file)

    assert detected == root


def test_tui_follow_up_context_keeps_last_turn_even_if_success(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=StaticPlanner(make_plan()),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )
    app = JarvisTextualApp(
        orchestrator,
        config=config,
        config_path=tmp_path / "config.toml",
        cwd=tmp_path,
        assume_yes=False,
        suggest_only=False,
    )
    result = InteractionResult(
        plan=ActionPlan(
            user_message="hola",
            intent="system-info",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=True,
            explanation="demo",
            proposed_steps=["one"],
            command_preview=None,
            needs_confirmation=False,
            selected_tool="tool_system_info",
            tool_args={},
        ),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=True,
        confirmed=True,
        blocked=False,
        summary="ok",
        stdout="stdout demo",
        stderr="",
        returncode=0,
    )
    app.result_history = [result]
    app.last_result = result

    context = app._build_follow_up_context()

    assert context
    assert any(isinstance(item, dict) and item.get("intent") == "system-info" for item in context)
    assert any(isinstance(item, dict) and item.get("task_complete") is True for item in context)
