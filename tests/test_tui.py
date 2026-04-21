import io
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
import jarvis.tui.app as tui_app_module
from jarvis.tui.app import (
    _extract_reference_image_url,
    _extract_reference_image_urls,
    _consume_duplicate_key_stream,
    _detect_project_root,
    _is_duplicate_paste,
    _looks_like_image_url,
    _looks_like_recent_duplicate_in_value,
    _normalize_pasted_prompt_text,
    _pick_renderable_reference_image,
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
        assert app.query_one("#update-now", Button)
        assert app.query_one("#web-image-panel")
        assert app.query_one("#stop-run", Button)
        assert app.query_one("#technical-info", Collapsible).collapsed is True
        assert app.query_one("#conversation-log", TextArea).soft_wrap is False
        app.action_open_config()
        await pilot.pause()
        assert app.screen_stack[-1].query_one("#config-update", Button)
        assert app.screen_stack[-1].query_one("#cfg-lab-mode")
        assert app.screen_stack[-1].query_one("#cfg-lab-hard-barriers")
        assert app.screen_stack[-1].query_one("#cfg-max-chain-steps")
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


@pytest.mark.anyio
async def test_stop_all_clears_pending_and_updates_status(tmp_path, monkeypatch) -> None:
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

    monkeypatch.setattr(tui_app_module, "terminate_all_running_commands", lambda: 2)

    async with app.run_test() as pilot:
        before_stop_epoch = app._stop_epoch
        app.pending_prepared = PreparedAction(
            plan=make_plan(),
            effective_risk=RiskLevel.LOW,
            needs_confirmation=True,
            warnings=[],
            blocked=False,
            command_preview="echo demo",
        )
        app.pending_runtime = RuntimeOptions(cwd=tmp_path)
        app.pending_kind = "confirm"
        app._toggle_confirmation(True)
        app._set_busy(True)

        app.action_stop_all()
        await pilot.pause()

        assert app.pending_prepared is None
        assert app.pending_runtime is None
        assert app.busy is False
        assert app._stop_epoch == before_stop_epoch + 1
        assert app.query_one("#confirm-bar").display is False


@pytest.mark.anyio
async def test_reference_image_panel_hides_when_no_candidate_is_renderable(tmp_path, monkeypatch) -> None:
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
            user_message="noticia",
            intent="web-open",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=True,
            explanation="demo",
            proposed_steps=["one"],
            command_preview=None,
            needs_confirmation=False,
            selected_tool="tool_web_open",
            tool_args={},
        ),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=True,
        confirmed=True,
        blocked=False,
        summary="ok",
        stdout="",
        stderr="",
        returncode=0,
        data={"images": [{"url": "https://bad.example.com/image.jpg"}]},
    )

    monkeypatch.setattr(
        tui_app_module,
        "_extract_reference_image_urls",
        lambda _result: ["https://bad.example.com/image.jpg", "https://bad2.example.com/other.png"],
    )
    monkeypatch.setattr(tui_app_module, "_pick_renderable_reference_image", lambda _urls: None)

    async with app.run_test() as pilot:
        app._image_support_enabled = True
        app._set_image_reference("https://ok.example.com/previous.png", image_widget=Button("tmp"))
        await pilot.pause()

        app._maybe_update_reference_image(result)
        await pilot.pause()

        panel = app.query_one("#web-image-panel")
        feedback = app.query_one("#feedback-log", TextArea)
        assert panel.display is False
        assert "Intenté varias imágenes de referencia" in feedback.text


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


def test_extract_reference_image_url_from_web_open_result() -> None:
    result = InteractionResult(
        plan=ActionPlan(
            user_message="abre imagen",
            intent="web-open",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=True,
            explanation="demo",
            proposed_steps=["one"],
            command_preview=None,
            needs_confirmation=False,
            selected_tool="tool_web_open",
            tool_args={},
        ),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=True,
        confirmed=True,
        blocked=False,
        summary="ok",
        stdout="",
        stderr="",
        returncode=0,
        data={
            "url": "https://example.com/captura.png",
            "content_type": "image/png",
        },
    )

    assert _extract_reference_image_url(result) == "https://example.com/captura.png"


def test_extract_reference_image_url_from_nested_data() -> None:
    result = InteractionResult(
        plan=ActionPlan(
            user_message="sigue links",
            intent="web-follow",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=True,
            explanation="demo",
            proposed_steps=["one"],
            command_preview=None,
            needs_confirmation=False,
            selected_tool="tool_web_follow_links",
            tool_args={},
        ),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=True,
        confirmed=True,
        blocked=False,
        summary="ok",
        stdout="",
        stderr="",
        returncode=0,
        data={
            "visited_pages": [
                {"url": "https://example.com/post"},
                {"links": [{"url": "https://cdn.example.com/assets/preview.webp"}]},
            ]
        },
    )

    assert _extract_reference_image_url(result) == "https://cdn.example.com/assets/preview.webp"


def test_extract_reference_image_urls_collects_multiple_candidates() -> None:
    result = InteractionResult(
        plan=ActionPlan(
            user_message="imagen noticia",
            intent="web-open",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=True,
            explanation="demo",
            proposed_steps=["one"],
            command_preview=None,
            needs_confirmation=False,
            selected_tool="tool_web_open",
            tool_args={},
        ),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=True,
        confirmed=True,
        blocked=False,
        summary="ok",
        stdout="Imagen: https://cdn.example.com/third.webp",
        stderr="",
        returncode=0,
        data={
            "images": [
                {"url": "https://cdn.example.com/first.jpg"},
                {"url": "https://cdn.example.com/second.png"},
            ]
        },
    )

    assert _extract_reference_image_urls(result)[:3] == [
        "https://cdn.example.com/first.jpg",
        "https://cdn.example.com/second.png",
        "https://cdn.example.com/third.webp",
    ]


def test_pick_renderable_reference_image_skips_invalid_candidate() -> None:
    attempts: list[str] = []

    def fake_builder(url: str) -> object | None:
        attempts.append(url)
        if url.endswith("bad.jpg"):
            return None
        return {"ok": url}

    selected = _pick_renderable_reference_image(
        ["https://example.com/bad.jpg", "https://example.com/good.png"],
        builder=fake_builder,
    )

    assert selected == ("https://example.com/good.png", {"ok": "https://example.com/good.png"})
    assert attempts == ["https://example.com/bad.jpg", "https://example.com/good.png"]


def test_looks_like_image_url() -> None:
    assert _looks_like_image_url("https://example.com/a/b/image.jpeg")
    assert _looks_like_image_url("https://example.com/a/b/image.png?width=1024")
    assert not _looks_like_image_url("https://example.com/noticia")


def test_preferred_image_widget_protocols_prioritize_confirmed_kitty_tgp(monkeypatch) -> None:
    monkeypatch.setenv("KITTY_WINDOW_ID", "42")
    monkeypatch.setenv("TERM", "xterm-kitty")
    monkeypatch.setattr(tui_app_module, "_TEXTUAL_IMAGE_TGP_SUPPORTED", True)
    monkeypatch.setattr(tui_app_module, "_TEXTUAL_IMAGE_SIXEL_SUPPORTED", False)

    protocols = tui_app_module._preferred_image_widget_protocols()

    assert protocols[0] == "tgp"


def test_preferred_image_widget_protocols_skip_unsupported_binary_protocols(monkeypatch) -> None:
    monkeypatch.setenv("KITTY_WINDOW_ID", "42")
    monkeypatch.setenv("TERM", "xterm-kitty")
    monkeypatch.setattr(tui_app_module, "_TEXTUAL_IMAGE_TGP_SUPPORTED", False)
    monkeypatch.setattr(tui_app_module, "_TEXTUAL_IMAGE_SIXEL_SUPPORTED", False)

    protocols = tui_app_module._preferred_image_widget_protocols()

    assert protocols == ["auto", "halfcell", "unicode"]


def test_build_textual_image_widget_retries_tgp_then_sixel(monkeypatch) -> None:
    calls: list[tuple[str, bytes]] = []

    def failing_tgp(source: object, **_kwargs: object) -> object:
        payload = source.read() if hasattr(source, "read") else b""  # type: ignore[attr-defined]
        calls.append(("tgp", payload))
        raise RuntimeError("tgp unsupported")

    def working_sixel(source: object, **_kwargs: object) -> object:
        payload = source.read() if hasattr(source, "read") else b""  # type: ignore[attr-defined]
        calls.append(("sixel", payload))
        return {"renderer": "sixel"}

    monkeypatch.setattr(
        tui_app_module,
        "_load_textual_image_widget_classes",
        lambda: {"tgp": failing_tgp, "sixel": working_sixel},
    )
    monkeypatch.setattr(tui_app_module, "_preferred_image_widget_protocols", lambda: ["tgp", "sixel"])
    monkeypatch.setattr(
        tui_app_module,
        "_resolve_image_source_factory",
        lambda _url: (lambda: io.BytesIO(b"fake-image-bytes")),
    )

    widget = tui_app_module._build_textual_image_widget("https://example.com/imagen.jpeg")

    assert widget == {"renderer": "sixel"}
    assert calls == [("tgp", b"fake-image-bytes"), ("sixel", b"fake-image-bytes")]


def test_resolve_image_source_factory_fetches_http_image(monkeypatch) -> None:
    monkeypatch.setattr(tui_app_module, "_fetch_image_bytes", lambda _url: b"abc")

    class DummyImage:
        def copy(self) -> str:
            return "pil-image"

        def __enter__(self) -> "DummyImage":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    class DummyPIL:
        @staticmethod
        def open(_source: object) -> DummyImage:
            return DummyImage()

    import sys

    monkeypatch.setitem(sys.modules, "PIL", type("PILModule", (), {"Image": DummyPIL})())
    monkeypatch.setitem(sys.modules, "PIL.Image", DummyPIL)

    factory = tui_app_module._resolve_image_source_factory("https://example.com/imagen.png")

    assert factory is not None
    source = factory()
    assert source == "pil-image"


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
