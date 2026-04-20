from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlparse

from textual import events
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Collapsible, Footer, Header, Input, Static, TabbedContent, TabPane, TextArea

from jarvis.config import AppConfig, save_config
from jarvis.core import ExecutionMode, Orchestrator, RuntimeOptions, SessionMemory
from jarvis.core.models import InteractionResult, PreparedAction, RiskLevel


UPDATE_REPO_URL = "https://github.com/miangeldev/jarvis"


class PromptInput(Input):
    """Single-line prompt input that accepts multi-line paste payloads."""

    DUPLICATE_PASTE_WINDOW_SECONDS = 2.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._last_paste_text = ""
        self._last_paste_at = 0.0
        self._suppressed_stream = ""
        self._suppress_until = 0.0

    def _on_paste(self, event: events.Paste) -> None:
        self._insert_paste_text(event.text)
        event.stop()

    def action_paste(self) -> None:
        self._insert_paste_text(self.app.clipboard)

    def _insert_paste_text(self, text: str) -> None:
        normalized = _normalize_pasted_prompt_text(text)
        if not normalized:
            return

        now = monotonic()
        if _is_duplicate_paste(
            previous_text=self._last_paste_text,
            previous_at=self._last_paste_at,
            candidate_text=normalized,
            now=now,
            window_seconds=self.DUPLICATE_PASTE_WINDOW_SECONDS,
        ):
            return
        if _looks_like_recent_duplicate_in_value(
            value=self.value,
            selection_start=self.selection.start,
            candidate_text=normalized,
            previous_at=self._last_paste_at,
            now=now,
            window_seconds=self.DUPLICATE_PASTE_WINDOW_SECONDS,
        ):
            return

        self._last_paste_text = normalized
        self._last_paste_at = now
        self._suppressed_stream = normalized
        self._suppress_until = now + self.DUPLICATE_PASTE_WINDOW_SECONDS
        selection = self.selection
        if selection.is_empty:
            self.insert_text_at_cursor(normalized)
        else:
            self.replace(normalized, *selection)

    async def _on_key(self, event: events.Key) -> None:
        now = monotonic()
        if event.is_printable and event.character and _should_suppress_duplicate_key_stream(
            character=event.character,
            now=now,
            suppress_until=self._suppress_until,
            current_stream=self._suppressed_stream,
        ):
            self._suppressed_stream = _consume_duplicate_key_stream(
                character=event.character,
                stream=self._suppressed_stream,
            )
            event.stop()
            event.prevent_default()
            return
        if now > self._suppress_until:
            self._suppressed_stream = ""
        await super()._on_key(event)


class PlanningCompleted(Message):
    def __init__(self, user_message: str, runtime: RuntimeOptions, prepared: PreparedAction) -> None:
        self.user_message = user_message
        self.runtime = runtime
        self.prepared = prepared
        super().__init__()


class PlanningFailed(Message):
    def __init__(self, user_message: str, error: str) -> None:
        self.user_message = user_message
        self.error = error
        super().__init__()


class ExecutionCompleted(Message):
    def __init__(self, result: InteractionResult) -> None:
        self.result = result
        super().__init__()


class ExecutionProgress(Message):
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        super().__init__()


class UpdateCompleted(Message):
    def __init__(self, result: "SelfUpdateResult") -> None:
        self.result = result
        super().__init__()


@dataclass(slots=True)
class ConfigUpdate:
    config: AppConfig
    path: Path


@dataclass(slots=True)
class UpdateRequest:
    repo_url: str


@dataclass(slots=True)
class SelfUpdateResult:
    success: bool
    summary: str
    stdout: str = ""
    stderr: str = ""
    repo_root: str = ""


class ConfigScreen(ModalScreen[ConfigUpdate | UpdateRequest | None]):
    CSS = """
    ConfigScreen {
        align: center middle;
    }

    #config-dialog {
        width: 92;
        height: 90%;
        border: round #3a3a3a;
        background: #161616;
        padding: 1 2;
    }

    #config-title {
        text-style: bold;
        color: #f1f1f1;
        margin-bottom: 1;
    }

    .config-label {
        color: #bfbfbf;
        margin-top: 1;
    }

    .config-input {
        margin-top: 0;
    }

    #config-scroll {
        height: 1fr;
    }

    #config-error {
        min-height: 2;
        color: #d9a441;
        margin-top: 1;
    }

    #config-actions {
        height: auto;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancelar"),
        Binding("ctrl+s", "save", "Guardar"),
    ]

    def __init__(self, config: AppConfig, config_path: Path) -> None:
        super().__init__()
        self.config = config
        self.config_path = config_path

    def compose(self) -> ComposeResult:
        with Vertical(id="config-dialog"):
            yield Static(f"Configuración de Jarvis\n{self.config_path}", id="config-title")
            with VerticalScroll(id="config-scroll"):
                yield Static("Provider", classes="config-label")
                yield Input(self.config.provider, id="cfg-provider", classes="config-input")
                yield Static("API key", classes="config-label")
                yield Input(self.config.api_key or "", id="cfg-api-key", password=True, classes="config-input")
                yield Static("Base URL", classes="config-label")
                yield Input(self.config.base_url, id="cfg-base-url", classes="config-input")
                yield Static("Modelo", classes="config-label")
                yield Input(self.config.model, id="cfg-model", classes="config-input")
                yield Static("Timeout (segundos)", classes="config-label")
                yield Input(str(self.config.timeout), id="cfg-timeout", classes="config-input")
                yield Static("Shell", classes="config-label")
                yield Input(self.config.shell, id="cfg-shell", classes="config-input")
                yield Static("History dir", classes="config-label")
                yield Input(str(self.config.history_dir), id="cfg-history-dir", classes="config-input")
                yield Static("Allowed directories (separadas por coma)", classes="config-label")
                yield Input(
                    _join_paths(self.config.allowed_directories),
                    id="cfg-allowed-directories",
                    classes="config-input",
                )
                yield Static("Protected directories (separadas por coma)", classes="config-label")
                yield Input(
                    _join_paths(self.config.protected_directories),
                    id="cfg-protected-directories",
                    classes="config-input",
                )
                yield Static("Command allowlist (separada por coma)", classes="config-label")
                yield Input(
                    ", ".join(self.config.command_allowlist),
                    id="cfg-command-allowlist",
                    classes="config-input",
                )
                yield Static("Command denylist (separada por coma)", classes="config-label")
                yield Input(
                    ", ".join(self.config.command_denylist),
                    id="cfg-command-denylist",
                    classes="config-input",
                )
                yield Checkbox("Verbose", value=self.config.verbose, id="cfg-verbose")
                yield Checkbox("Color", value=self.config.color, id="cfg-color")
                yield Checkbox(
                    "Confirmar acciones seguras",
                    value=self.config.confirm_safe_actions,
                    id="cfg-confirm-safe-actions",
                )
                yield Checkbox("Paranoia mode", value=self.config.paranoia_mode, id="cfg-paranoia-mode")
                yield Checkbox("JSON mode", value=self.config.json_mode, id="cfg-json-mode")
            yield Static("", id="config-error")
            with Horizontal(id="config-actions"):
                yield Button("Guardar", id="config-save", variant="success")
                yield Button("Actualizar", id="config-update", variant="primary")
                yield Button("Cancelar", id="config-cancel", variant="default")

    def on_mount(self) -> None:
        self.query_one("#cfg-provider", Input).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "config-save":
            self.action_save()
        elif event.button.id == "config-update":
            self.action_update()
        elif event.button.id == "config-cancel":
            self.action_cancel()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        try:
            config = AppConfig(
                provider=self.query_one("#cfg-provider", Input).value.strip() or "openai-compatible",
                api_key=self.query_one("#cfg-api-key", Input).value.strip() or None,
                base_url=self.query_one("#cfg-base-url", Input).value.strip() or "https://api.openai.com/v1",
                model=self.query_one("#cfg-model", Input).value.strip() or "gpt-4.1-mini",
                timeout=float(self.query_one("#cfg-timeout", Input).value.strip() or "30.0"),
                verbose=self.query_one("#cfg-verbose", Checkbox).value,
                color=self.query_one("#cfg-color", Checkbox).value,
                confirm_safe_actions=self.query_one("#cfg-confirm-safe-actions", Checkbox).value,
                paranoia_mode=self.query_one("#cfg-paranoia-mode", Checkbox).value,
                json_mode=self.query_one("#cfg-json-mode", Checkbox).value,
                shell=self.query_one("#cfg-shell", Input).value.strip() or "/bin/bash",
                history_dir=Path(self.query_one("#cfg-history-dir", Input).value.strip()).expanduser(),
                allowed_directories=_split_paths(self.query_one("#cfg-allowed-directories", Input).value),
                protected_directories=_split_paths(self.query_one("#cfg-protected-directories", Input).value),
                command_allowlist=_split_list(self.query_one("#cfg-command-allowlist", Input).value),
                command_denylist=_split_list(self.query_one("#cfg-command-denylist", Input).value),
            )
        except ValueError as exc:
            self.query_one("#config-error", Static).update(f"No pude guardar: {exc}")
            return
        self.dismiss(ConfigUpdate(config=config, path=self.config_path))

    def action_update(self) -> None:
        self.dismiss(UpdateRequest(repo_url=UPDATE_REPO_URL))


class SudoPasswordScreen(ModalScreen[str | None]):
    CSS = """
    SudoPasswordScreen {
        align: center middle;
    }

    #sudo-dialog {
        width: 72;
        height: auto;
        border: round #3a3a3a;
        background: #161616;
        padding: 1 2;
    }

    #sudo-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #sudo-hint {
        color: #bfbfbf;
        margin-bottom: 1;
    }

    #sudo-error {
        color: #d9a441;
        min-height: 1;
        margin-top: 1;
    }

    #sudo-actions {
        height: auto;
        margin-top: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancelar"), Binding("enter", "submit", "Enviar")]

    def compose(self) -> ComposeResult:
        with Vertical(id="sudo-dialog"):
            yield Static("Contraseña de administrador", id="sudo-title")
            yield Static(
                "Este paso usa sudo. La contraseña se usará solo para este comando y no se guarda.",
                id="sudo-hint",
            )
            yield Input("", id="sudo-password", password=True)
            yield Static("", id="sudo-error")
            with Horizontal(id="sudo-actions"):
                yield Button("Continuar", id="sudo-submit", variant="success")
                yield Button("Cancelar", id="sudo-cancel", variant="default")

    def on_mount(self) -> None:
        self.query_one("#sudo-password", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "sudo-password":
            self.action_submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "sudo-submit":
            self.action_submit()
        elif event.button.id == "sudo-cancel":
            self.action_cancel()

    def action_submit(self) -> None:
        password = self.query_one("#sudo-password", Input).value
        if not password:
            self.query_one("#sudo-error", Static).update("Escribe la contraseña o cancela.")
            return
        self.dismiss(password)

    def action_cancel(self) -> None:
        self.dismiss(None)


class JarvisTextualApp(App[None]):
    CSS = """
    Screen {
        background: #111111;
        color: #f1f1f1;
    }

    Header {
        dock: top;
    }

    Footer {
        dock: bottom;
    }

    #body {
        layout: vertical;
        height: 1fr;
    }

    #top-row {
        layout: horizontal;
        height: 1fr;
    }

    #conversation-panel, #sidebar {
        height: 1fr;
        border: round #2f2f2f;
        background: #161616;
        padding: 1;
    }

    #technical-shell {
        border: round #2f2f2f;
        background: #161616;
        padding: 1;
        margin-top: 1;
        padding-top: 0;
        height: 4;
    }

    #conversation-panel {
        width: 2fr;
        margin: 0 1 0 0;
    }

    #sidebar {
        layout: vertical;
        width: 1fr;
        overflow-y: auto;
    }

    #technical-shell.expanded {
        height: 19;
    }

    #intro {
        color: #bdbdbd;
        margin-bottom: 1;
    }

    .section-title {
        color: #d4d4d4;
        text-style: bold;
        margin: 0 0 1 0;
    }

    #conversation-log, #feedback-log {
        height: 1fr;
        border: tall #262626;
        background: #121212;
    }

    #feedback-log {
        min-height: 4;
    }

    #status-summary {
        min-height: 5;
        border: tall #262626;
        background: #121212;
        color: #d6d6d6;
        padding: 1;
        margin-bottom: 1;
    }

    #composer {
        dock: bottom;
        height: 3;
        margin-top: 1;
    }

    #prompt {
        width: 1fr;
        margin-right: 1;
    }

    #actions {
        height: auto;
        margin-top: 1;
        dock: bottom;
    }

    #confirm-bar {
        height: auto;
        margin-top: 1;
        border: tall #2f2f2f;
        background: #141414;
        padding: 0 1;
    }

    #confirm-hint {
        width: 1fr;
        color: #bfbfbf;
        padding-top: 1;
    }

    #technical-info {
        height: auto;
    }

    .tech-area {
        height: 1fr;
        border: tall #262626;
        background: #121212;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+i", "toggle_info", "Info"),
        Binding("ctrl+r", "reuse_output", "Usar salida"),
        Binding("ctrl+g", "open_config", "Config"),
        Binding("ctrl+y", "confirm_pending", "Confirmar"),
        Binding("ctrl+n", "cancel_pending", "Cancelar"),
        Binding("ctrl+l", "focus_prompt", "Entrada"),
        Binding("ctrl+c", "quit", "Salir"),
    ]

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        config: AppConfig,
        config_path: Path,
        cwd: Path,
        assume_yes: bool,
        suggest_only: bool,
        initial_message: str | None = None,
    ) -> None:
        super().__init__()
        self.orchestrator = orchestrator
        self.config = config
        self.config_path = config_path
        self.cwd = cwd
        self.assume_yes = assume_yes
        self.default_suggest_only = suggest_only
        self.initial_message = initial_message
        self.session_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        self.busy = False
        self.pending_prepared: PreparedAction | None = None
        self.pending_runtime: RuntimeOptions | None = None
        self.pending_kind = "confirm"
        self.last_result: InteractionResult | None = None
        self.result_history: list[InteractionResult] = []
        self.memory = SessionMemory()
        self.include_output_in_next_request = False
        self._chat_text = ""
        self._feedback_text = ""
        self._technical_plan = "Sin plan todavia."
        self._technical_context = "Sin contexto todavía."
        self._technical_trace = "Sin trazas todavia."
        self._technical_stdout = "Sin salida."
        self._technical_stderr = "Sin errores."

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="body"):
            with Horizontal(id="top-row"):
                with Vertical(id="conversation-panel"):
                    yield Static(
                        "Habla con tu PC por texto. Te iré contando en gris lo que estoy preparando o ejecutando.",
                        id="intro",
                    )
                    yield TextArea(
                        "",
                        id="conversation-log",
                        read_only=True,
                        show_cursor=False,
                        soft_wrap=False,
                        classes="tech-area",
                    )
                    with Horizontal(id="composer"):
                        yield PromptInput(placeholder="Escribe una instrucción…", id="prompt")
                        yield Button("Enviar", id="send", variant="primary")
                        yield Button("Solo plan", id="plan-only")
                with Vertical(id="sidebar"):
                    yield Static("Qué estoy haciendo", classes="section-title")
                    yield Static("Listo para la siguiente instrucción.", id="status-summary")
                    yield TextArea(
                        "",
                        id="feedback-log",
                        read_only=True,
                        show_cursor=False,
                        soft_wrap=True,
                        classes="tech-area",
                    )
                    with Horizontal(id="actions"):
                        yield Button("Info", id="toggle-info")
                        yield Button("Usar salida", id="reuse-output", disabled=True)
                        yield Button("Config", id="open-config")
            with Horizontal(id="confirm-bar"):
                yield Static(
                    "Confirmación pendiente: usa botones, Ctrl+Y/Ctrl+N o /confirm /cancel.",
                    id="confirm-hint",
                )
                yield Button("Confirmar", id="confirm", variant="success")
                yield Button("Cancelar", id="cancel", variant="error")
            with Vertical(id="technical-shell"):
                yield Static("Información técnica", classes="section-title")
                with Collapsible(title="Detalles de ejecución", collapsed=True, id="technical-info"):
                    with TabbedContent(initial="plan"):
                        with TabPane("Plan", id="plan"):
                            yield TextArea(
                                "Sin plan todavía.",
                                id="technical-plan",
                                read_only=True,
                                show_cursor=False,
                                soft_wrap=True,
                                classes="tech-area",
                            )
                        with TabPane("Contexto", id="context"):
                            yield TextArea(
                                "Sin contexto todavía.",
                                id="technical-context",
                                read_only=True,
                                show_cursor=False,
                                soft_wrap=True,
                                classes="tech-area",
                            )
                        with TabPane("Trazas", id="trace"):
                            yield TextArea(
                                "Sin trazas todavía.",
                                id="technical-trace",
                                read_only=True,
                                show_cursor=False,
                                soft_wrap=True,
                                classes="tech-area",
                            )
                        with TabPane("STDOUT", id="stdout"):
                            yield TextArea(
                                "Sin salida.",
                                id="technical-stdout",
                                read_only=True,
                                show_cursor=False,
                                soft_wrap=True,
                                classes="tech-area",
                            )
                        with TabPane("STDERR", id="stderr"):
                            yield TextArea(
                                "Sin errores.",
                                id="technical-stderr",
                                read_only=True,
                                show_cursor=False,
                                soft_wrap=True,
                                classes="tech-area",
                            )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#prompt", Input).focus()
        self._sync_technical_shell()
        self._toggle_confirmation(False)
        self._feedback("Listo. Puedes preguntarme por el sistema, archivos o tareas de desarrollo.")
        if self.initial_message:
            self.call_after_refresh(self._submit_initial_message)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "prompt":
            self._submit_prompt()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "send":
            self._submit_prompt()
        elif button_id == "plan-only":
            self._submit_prompt(force_suggest_only=True)
        elif button_id == "toggle-info":
            self.action_toggle_info()
        elif button_id == "reuse-output":
            self.action_reuse_output()
        elif button_id == "open-config":
            self.action_open_config()
        elif button_id == "confirm":
            self._confirm_pending(True)
        elif button_id == "cancel":
            self._confirm_pending(False)

    def action_toggle_info(self) -> None:
        collapsible = self.query_one("#technical-info", Collapsible)
        collapsible.collapsed = not collapsible.collapsed
        self._sync_technical_shell()

    def on_collapsible_toggled(self, event: Collapsible.Toggled) -> None:
        if event.collapsible.id == "technical-info":
            self._sync_technical_shell()

    def action_reuse_output(self) -> None:
        if not self.last_result:
            return
        self.include_output_in_next_request = True
        self._feedback("Incluiré la salida técnica anterior en la próxima petición.", kind="muted")
        prompt = self.query_one("#prompt", Input)
        if not prompt.value.strip():
            prompt.value = "Sigue desde la última salida técnica y ayúdame a resolver el problema."
        prompt.focus()

    def action_focus_prompt(self) -> None:
        self.query_one("#prompt", Input).focus()

    def action_open_config(self) -> None:
        self.push_screen(ConfigScreen(self.config, self.config_path), self._on_config_closed)

    def action_confirm_pending(self) -> None:
        if self.pending_prepared is None or self.busy:
            return
        self._confirm_pending(True)

    def action_cancel_pending(self) -> None:
        if self.pending_prepared is None or self.busy:
            return
        self._confirm_pending(False)

    def _submit_initial_message(self) -> None:
        prompt = self.query_one("#prompt", Input)
        prompt.value = self.initial_message or ""
        self._submit_prompt()

    def _submit_prompt(self, force_suggest_only: bool | None = None) -> None:
        if self.busy:
            return
        prompt = self.query_one("#prompt", Input)
        message = prompt.value.strip()
        if not message:
            return
        command = message.casefold()
        if command in {"/confirm", "confirmar"} and self.pending_prepared is not None:
            prompt.value = ""
            self._confirm_pending(True)
            return
        if command in {"/cancel", "cancelar"} and self.pending_prepared is not None:
            prompt.value = ""
            self._confirm_pending(False)
            return
        if self.pending_prepared is not None:
            self.pending_prepared = None
            self.pending_runtime = None
            self.pending_kind = "confirm"
            self._toggle_confirmation(False)
            self._set_confirmation_hint(
                "Confirmación pendiente: usa botones, Ctrl+Y/Ctrl+N o /confirm /cancel."
            )
            self._set_confirmation_labels("Confirmar", "Cancelar")
            self._feedback("Descarto el plan pendiente y preparo uno nuevo.", kind="muted")
        prompt.value = ""
        self._append_user_message(message)
        self._set_busy(True)
        runtime = RuntimeOptions(
            cwd=self.cwd,
            assume_yes=self.assume_yes,
            suggest_only=self.default_suggest_only if force_suggest_only is None else force_suggest_only,
            session_id=self.session_id,
            conversation_context=self.memory.context_for_request(message, self.cwd),
            follow_up_context=self._build_follow_up_context(),
        )
        self._feedback("Estoy preparando un plan seguro para esa petición.")
        self._update_status("Entiendo lo que pides.\n\nEstoy evaluando la mejor herramienta y el nivel de riesgo.")
        self._plan_request(message, runtime)

    def _confirm_pending(self, confirmed: bool) -> None:
        if self.pending_prepared is None or self.pending_runtime is None or self.busy:
            return
        prepared = self.pending_prepared
        runtime = self.pending_runtime
        pending_kind = self.pending_kind
        self.pending_prepared = None
        self.pending_runtime = None
        self.pending_kind = "confirm"
        self._toggle_confirmation(False)
        self._set_confirmation_hint(
            "Confirmación pendiente: usa botones, Ctrl+Y/Ctrl+N o /confirm /cancel."
        )
        self._set_confirmation_labels("Confirmar", "Cancelar")
        self._set_busy(True)
        if confirmed:
            if pending_kind == "continue":
                self._feedback("Confirmación recibida. Retomo la cadena desde el siguiente paso.")
                self._update_status("Continuando tarea.\n\nSigo desde el último paso preparado.")
            elif pending_kind == "policy_override":
                self._feedback("Confirmación recibida. Ejecutaré la acción bloqueada por política.")
                self._update_status("Override de política confirmado.\n\nEjecuto el comando bajo tu confirmación explícita.")
            else:
                self._feedback("Confirmación recibida. Voy a ejecutar el plan.")
                self._update_status("Plan confirmado.\n\nEstoy ejecutando la acción local.")
        else:
            if pending_kind == "continue":
                self._feedback("Has detenido la cadena por ahora. El contexto sigue cargado.", kind="warning")
                self._update_status("Cadena pausada.\n\nNo sigo ejecutando, pero mantengo el contexto listo.")
            elif pending_kind == "policy_override":
                self._feedback("Has cancelado la acción bloqueada. No ejecutaré el comando.", kind="warning")
                self._update_status("Acción cancelada.\n\nSe mantuvo el bloqueo porque no confirmaste override.")
            else:
                self._feedback("Has cancelado la ejecución. No toco nada.", kind="warning")
                self._update_status("Ejecución cancelada.\n\nEl plan queda visible por si quieres ajustarlo.")
        if confirmed and _prepared_requires_sudo_password(prepared):
            self._set_busy(False)
            self._feedback("Este paso requiere sudo. Necesito la contraseña para ejecutarlo una sola vez.", kind="muted")
            self.push_screen(
                SudoPasswordScreen(),
                lambda password: self._on_sudo_password_screen_closed(password, prepared, runtime, pending_kind),
            )
            return
        self._execute_prepared(prepared, runtime, confirmed)

    def _on_sudo_password_screen_closed(
        self,
        password: str | None,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        pending_kind: str,
    ) -> None:
        if password is None:
            self.pending_prepared = prepared
            self.pending_runtime = runtime
            self.pending_kind = pending_kind
            if pending_kind == "continue":
                self._set_confirmation_labels("Continuar", "Detener")
                self._set_confirmation_hint(
                    "Hay más pasos listos. Pulsa Continuar (o Ctrl+Y) para seguir sin perder contexto."
                )
            elif pending_kind == "policy_override":
                self._set_confirmation_labels("Ejecutar igual", "Cancelar")
                self._set_confirmation_hint(
                    "Acción bloqueada: revisa el comando y confirma si quieres ejecutar bajo tu responsabilidad."
                )
            else:
                self._set_confirmation_labels("Confirmar", "Cancelar")
                self._set_confirmation_hint(
                    "Confirmación necesaria para ejecutar el plan. Puedes usar botones o Ctrl+Y/Ctrl+N."
                )
            self._toggle_confirmation(True)
            self._set_busy(False)
            self._feedback("Cancelaste la contraseña de sudo. No ejecuté el paso.", kind="warning")
            self._update_status("Ejecución pausada.\n\nEl paso sigue pendiente para que puedas confirmar de nuevo.")
            return
        self._feedback("Contraseña recibida. Ejecutando el paso con sudo.", kind="muted")
        secured_runtime = replace(runtime, sudo_password=password)
        self._set_busy(True)
        self._execute_prepared(prepared, secured_runtime, confirmed=True)

    @work(thread=True, exclusive=True, exit_on_error=False)
    def _plan_request(self, user_message: str, runtime: RuntimeOptions) -> None:
        try:
            prepared = self.orchestrator.prepare(user_message, runtime)
        except Exception as exc:  # noqa: BLE001
            self.post_message(PlanningFailed(user_message, str(exc)))
            return
        self.post_message(PlanningCompleted(user_message, runtime, prepared))

    @work(thread=True, exclusive=True, exit_on_error=False)
    def _execute_prepared(self, prepared: PreparedAction, runtime: RuntimeOptions, confirmed: bool) -> None:
        result = self.orchestrator.execute(
            prepared,
            runtime,
            confirmed=confirmed,
            progress=lambda payload: self.post_message(ExecutionProgress(payload)),
        )
        self.post_message(ExecutionCompleted(result))

    @work(thread=True, exclusive=True, exit_on_error=False)
    def _run_self_update(self, repo_url: str) -> None:
        result = _update_from_github(
            repo_url=repo_url,
            app_file=Path(__file__).resolve(),
            timeout=max(45.0, self.config.timeout * 4),
        )
        self.post_message(UpdateCompleted(result))

    def on_planning_failed(self, message: PlanningFailed) -> None:
        self._set_busy(False)
        self._feedback(f"No pude preparar el plan: {message.error}", kind="warning")
        self._append_assistant_message(
            "No pude interpretar esa petición ahora mismo. Si quieres, abre la info técnica o reformúlala un poco."
        )
        self._update_status("Falló la planificación.\n\nLa info técnica puede dar pistas para corregirlo.")
        self._update_technical_outputs(
            plan_text=message.error,
            context_text=self._technical_context,
            trace_text=self._technical_trace,
            stdout="",
            stderr=message.error,
        )

    def on_planning_completed(self, message: PlanningCompleted) -> None:
        prepared = message.prepared
        self._technical_trace = "Sin trazas todavía."
        self._sync_text_area("#technical-trace", self._technical_trace)
        self._update_plan_panel(prepared, message.runtime.conversation_context)
        self._feedback("Plan preparado.")
        for step in prepared.plan.proposed_steps:
            self._feedback(step)
        if prepared.warnings:
            for warning in prepared.warnings:
                self._feedback(warning, kind="warning")

        if prepared.blocked:
            self.pending_prepared = prepared
            self.pending_runtime = message.runtime
            self.pending_kind = "policy_override"
            self._set_busy(False)
            self._set_confirmation_labels("Ejecutar igual", "Cancelar")
            self._set_confirmation_hint(
                "Acción bloqueada: revisa el comando y confirma si quieres ejecutar bajo tu responsabilidad."
            )
            self._toggle_confirmation(True)
            self._feedback("La política marcó esta acción como bloqueada.", kind="warning")
            self._feedback(
                "Si no ves botones, usa Ctrl+Y/Ctrl+N o escribe /confirm /cancel en el prompt.",
                kind="muted",
            )
            if prepared.command_preview:
                self._feedback(f"Intento: {prepared.command_preview}", kind="muted")
            self._update_status(
                "Acción bloqueada por política.\n\nRevisa el comando y decide si quieres ejecutar bajo tu responsabilidad."
            )
            self._append_assistant_message(_humanize_policy_blocked(prepared))
            return

        if message.runtime.suggest_only or prepared.plan.mode == ExecutionMode.SUGGEST_ONLY:
            self._feedback("Has pedido solo sugerencia, así que no ejecutaré nada.")
            self._update_status("Plan listo.\n\nNo he ejecutado nada porque pediste solo sugerencia.")
            self._execute_prepared(prepared, message.runtime, confirmed=False)
            return

        if prepared.plan.selected_tool == "tool_explain_only":
            self._update_status("Solo hace falta una explicación.\n\nNo hay nada que ejecutar.")
            self._execute_prepared(prepared, message.runtime, confirmed=False)
            return

        if prepared.needs_confirmation:
            if self.assume_yes and prepared.effective_risk in {RiskLevel.LOW, RiskLevel.MEDIUM}:
                self._feedback("La acción es de riesgo bajo o medio y `--yes` está activo. Continúo.")
                self._update_status("Plan aprobado automáticamente.\n\nEstoy ejecutando la acción.")
                self._execute_prepared(prepared, message.runtime, confirmed=True)
                return

            self.pending_prepared = prepared
            self.pending_runtime = message.runtime
            self.pending_kind = "confirm"
            self._set_busy(False)
            self._set_confirmation_labels("Confirmar", "Cancelar")
            self._set_confirmation_hint(
                "Confirmación necesaria para ejecutar el plan. Puedes usar botones o Ctrl+Y/Ctrl+N."
            )
            self._toggle_confirmation(True)
            self._feedback("Necesito tu confirmación antes de ejecutar.")
            self._feedback(
                "Si no ves botones, usa Ctrl+Y/Ctrl+N o escribe /confirm /cancel en el prompt.",
                kind="muted",
            )
            self._update_status("Plan preparado.\n\nRevísalo y pulsa Confirmar si quieres seguir.")
            self._append_assistant_message(_humanize_prepared(prepared))
            return

        self._feedback("El plan no necesita confirmación. Lo ejecuto ahora.")
        self._update_status("Plan seguro.\n\nEstoy ejecutando la acción local.")
        self._execute_prepared(prepared, message.runtime, confirmed=True)

    def on_execution_completed(self, message: ExecutionCompleted) -> None:
        result = message.result
        previous_active_path = self.memory.active_path
        working_directory_changed = self._apply_result_side_effects(result)
        self.memory.remember_turn(result.plan.user_message, result, self.cwd)
        self.last_result = result
        self.result_history.append(result)
        self.result_history[:] = self.result_history[-6:]
        self.include_output_in_next_request = False
        self._set_busy(False)
        self._toggle_confirmation(False)
        self.query_one("#reuse-output", Button).disabled = not bool(result.stdout or result.stderr)

        if result.executed and result.returncode == 0:
            self._feedback("Acción terminada.")
        elif result.blocked:
            self._feedback("Nada se ejecutó porque la política de seguridad lo bloqueó.", kind="warning")
        elif not result.confirmed and result.needs_confirmation:
            self._feedback("Ejecución detenida a la espera de confirmación o por cancelación.", kind="warning")
        elif result.returncode != 0:
            self._feedback("La acción terminó con un problema. Puedo seguir desde la salida técnica.", kind="warning")
        if result.policy_overridden:
            self._feedback("Acción ejecutada tras override explícito de política.", kind="warning")
        if working_directory_changed:
            self._feedback(f"Directorio de trabajo actual: {self.cwd}.", kind="muted")
        if self.memory.active_path and self.memory.active_path != previous_active_path:
            self._feedback(f"Contexto activo fijado en {self.memory.active_path}.", kind="muted")
        if result.continuation_available and result.continuation_prepared and result.continuation_runtime:
            self.pending_prepared = result.continuation_prepared
            self.pending_runtime = result.continuation_runtime
            self.pending_kind = "continue"
            self._set_confirmation_labels("Continuar", "Detener")
            self._set_confirmation_hint(
                "Hay más pasos listos. Pulsa Continuar (o Ctrl+Y) para seguir sin perder contexto."
            )
            self._set_busy(False)
            self._toggle_confirmation(True)
            self._feedback(result.continuation_reason, kind="muted")
            self._update_status(
                "Cadena en pausa.\n\nPuedo continuar desde el siguiente paso sin perder el contexto."
            )

        self._append_assistant_message(result.assistant_response or _humanize_result(result))
        self._update_technical_outputs(
            plan_text=json.dumps(_plan_payload_from_result(result), ensure_ascii=False, indent=2),
            context_text=json.dumps(self.memory.to_context_dict(), ensure_ascii=False, indent=2),
            trace_text=_format_trace(result.trace),
            stdout=result.stdout or "Sin salida.",
            stderr=result.stderr or "Sin errores.",
        )
        if not result.continuation_available:
            self._update_status(_status_from_result(result))

    def on_update_completed(self, message: UpdateCompleted) -> None:
        result = message.result
        self._set_busy(False)
        self._toggle_confirmation(False)
        self._feedback(result.summary, kind="muted" if result.success else "warning")
        if result.success:
            self._append_assistant_message(
                "Actualización completada. Reinicia Jarvis para cargar la versión más reciente."
            )
            self._update_status(
                "Actualización completada.\n\nReinicia Jarvis para aplicar cambios."
            )
        else:
            self._append_assistant_message(
                "No pude completar la actualización automática. Revisa la salida técnica para ver el motivo."
            )
            self._update_status(
                "Actualización fallida.\n\nLa salida técnica muestra el detalle del error."
            )
        self._update_technical_outputs(
            plan_text=json.dumps(
                {
                    "intent": "self-update",
                    "repo_url": UPDATE_REPO_URL,
                    "repo_root": result.repo_root,
                    "success": result.success,
                    "summary": result.summary,
                },
                ensure_ascii=False,
                indent=2,
            ),
            context_text=self._technical_context,
            trace_text=self._technical_trace,
            stdout=result.stdout or "Sin salida.",
            stderr=result.stderr or "Sin errores.",
        )

    def on_execution_progress(self, message: ExecutionProgress) -> None:
        payload = message.payload
        stage = str(payload.get("stage", ""))
        step = payload.get("step")
        if stage == "step_start":
            self._feedback(
                f"Paso {step}: {payload.get('explanation', 'preparando ejecución')}",
                kind="muted",
            )
            self._update_status(
                f"Encadenando pasos.\n\nPaso {step}: {payload.get('tool', 'herramienta local')} en curso."
            )
        elif stage == "step_done":
            summary = str(payload.get("summary", "Paso completado."))
            self._feedback(f"Paso {step} completado: {summary}", kind="muted")
        elif stage == "replan":
            self._feedback(str(payload.get("summary", "Preparando el siguiente paso.")), kind="muted")
        elif stage == "next_plan":
            self._feedback(
                f"Paso {step} planificado con {payload.get('tool', 'otra herramienta')}.",
                kind="muted",
            )
        elif stage == "awaiting_confirmation":
            self._feedback(str(payload.get("summary", "Necesito otra confirmación.")), kind="warning")
        elif stage == "awaiting_continue":
            self._feedback(str(payload.get("summary", "Puedo seguir desde el siguiente paso.")), kind="muted")

        trace_entry = payload.get("trace_entry")
        if isinstance(trace_entry, dict):
            current = []
            if self._technical_trace.strip() and self._technical_trace.strip() != "Sin trazas todavía.":
                current.append(self._technical_trace.strip())
            current.append(_format_trace_entry(trace_entry))
            self._technical_trace = "\n\n".join(current)
            self._sync_text_area("#technical-trace", self._technical_trace)

    def _append_user_message(self, message: str) -> None:
        self._chat_text = _append_block(self._chat_text, "Tú", message)
        self._sync_text_area("#conversation-log", self._chat_text)

    def _append_assistant_message(self, message: str) -> None:
        self._chat_text = _append_block(self._chat_text, "Jarvis", message)
        self._sync_text_area("#conversation-log", self._chat_text)

    def _feedback(self, message: str, *, kind: str = "muted") -> None:
        prefix = "[aviso] " if kind == "warning" else ""
        line = prefix + message
        self._feedback_text = self._feedback_text + ("\n" if self._feedback_text else "") + line
        self._sync_text_area("#feedback-log", self._feedback_text)

    def _update_status(self, text: str) -> None:
        self.query_one("#status-summary", Static).update(text)

    def _update_plan_panel(self, prepared: PreparedAction, context: dict[str, Any]) -> None:
        self._update_technical_outputs(
            plan_text=json.dumps(prepared.to_dict(), ensure_ascii=False, indent=2),
            context_text=json.dumps(context, ensure_ascii=False, indent=2),
            trace_text=self._technical_trace,
            stdout=self._technical_stdout,
            stderr=self._technical_stderr,
        )

    def _update_technical_outputs(
        self,
        *,
        plan_text: Any,
        context_text: Any,
        trace_text: Any,
        stdout: Any,
        stderr: Any,
    ) -> None:
        self._technical_plan = str(plan_text)
        self._technical_context = str(context_text)
        self._technical_trace = str(trace_text)
        self._technical_stdout = str(stdout)
        self._technical_stderr = str(stderr)
        self._sync_text_area("#technical-plan", self._technical_plan)
        self._sync_text_area("#technical-context", self._technical_context)
        self._sync_text_area("#technical-trace", self._technical_trace)
        self._sync_text_area("#technical-stdout", self._technical_stdout)
        self._sync_text_area("#technical-stderr", self._technical_stderr)

    def _toggle_confirmation(self, visible: bool) -> None:
        bar = self.query_one("#confirm-bar", Horizontal)
        # Compat across terminals/textual builds: keep both signals in sync.
        bar.display = visible
        bar.styles.display = "block" if visible else "none"
        bar.refresh(layout=True)

    def _set_confirmation_labels(self, confirm_label: str, cancel_label: str) -> None:
        self.query_one("#confirm", Button).label = confirm_label
        self.query_one("#cancel", Button).label = cancel_label

    def _set_confirmation_hint(self, text: str) -> None:
        self.query_one("#confirm-hint", Static).update(text)

    def _apply_result_side_effects(self, result: InteractionResult) -> bool:
        working_directory = result.data.get("working_directory") if isinstance(result.data, dict) else None
        if not isinstance(working_directory, str) or not working_directory.strip():
            return False
        new_cwd = Path(working_directory).expanduser().resolve()
        self.cwd = new_cwd
        self.memory.active_path = str(new_cwd)
        self.memory.active_project_name = new_cwd.name
        self.memory.project_aliases[new_cwd.name.casefold()] = str(new_cwd)
        return True

    def _sync_technical_shell(self) -> None:
        shell = self.query_one("#technical-shell", Vertical)
        collapsible = self.query_one("#technical-info", Collapsible)
        if collapsible.collapsed:
            shell.remove_class("expanded")
        else:
            shell.add_class("expanded")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.query_one("#send", Button).disabled = busy
        self.query_one("#plan-only", Button).disabled = busy
        self.query_one("#open-config", Button).disabled = busy
        self.query_one("#prompt", Input).disabled = busy
        confirmation_enabled = self.pending_prepared is not None and not busy
        self.query_one("#confirm", Button).disabled = not confirmation_enabled
        self.query_one("#cancel", Button).disabled = not confirmation_enabled

    def _build_follow_up_context(self) -> list[dict[str, object]]:
        if not self.result_history:
            return []
        context: list[dict[str, object]] = []
        for item in self.result_history[-2:]:
            context.append(
                {
                    "intent": item.plan.intent,
                    "tool": item.plan.selected_tool,
                    "summary": item.summary,
                    "returncode": item.returncode,
                }
            )
        last = self.last_result or self.result_history[-1]
        if last:
            context.append(last.to_follow_up_context())
            if self.include_output_in_next_request and last.returncode == 0 and not last.stderr:
                context.append(
                    {
                        "hint": "user_requested_output_reuse",
                        "stdout": last.stdout[:4000],
                        "stderr": last.stderr[:2000],
                    }
                )
        return context[-4:]

    def _on_config_closed(self, result: ConfigUpdate | UpdateRequest | None) -> None:
        if result is None:
            return
        if isinstance(result, UpdateRequest):
            self._feedback("Buscando cambios en GitHub y aplicando actualización local…", kind="muted")
            self._update_status(
                "Actualizando Jarvis.\n\nHaré pull del repositorio y refrescaré la instalación editable."
            )
            self._set_busy(True)
            self._run_self_update(result.repo_url)
            return
        save_config(result.config, result.path)
        self._apply_config(result.config)
        self._feedback("Configuración guardada.", kind="muted")
        self._append_assistant_message(
            f"He actualizado la configuración y la he guardado en {result.path}. "
            "Los próximos planes usarán estos valores."
        )
        self._update_status("Configuración actualizada.\n\nLos cambios se aplicarán a partir de la siguiente petición.")

    def _apply_config(self, config: AppConfig) -> None:
        current = self.config
        current.provider = config.provider
        current.api_key = config.api_key
        current.base_url = config.base_url
        current.model = config.model
        current.timeout = config.timeout
        current.verbose = config.verbose
        current.color = config.color
        current.confirm_safe_actions = config.confirm_safe_actions
        current.paranoia_mode = config.paranoia_mode
        current.json_mode = config.json_mode
        current.shell = config.shell
        current.history_dir = config.history_dir
        current.allowed_directories = config.allowed_directories
        current.protected_directories = config.protected_directories
        current.command_allowlist = config.command_allowlist
        current.command_denylist = config.command_denylist
        self.orchestrator.history.history_dir = current.history_dir
        self.orchestrator.history.history_dir.mkdir(parents=True, exist_ok=True)

    def _sync_text_area(self, selector: str, text: str) -> None:
        text_area = self.query_one(selector, TextArea)
        text_area.load_text(text)
        line_count = text.count("\n")
        column = len(text.rsplit("\n", 1)[-1]) if text else 0
        text_area.move_cursor((line_count, column))


def _humanize_prepared(prepared: PreparedAction) -> str:
    risk_map = {
        RiskLevel.LOW: "bajo",
        RiskLevel.MEDIUM: "medio",
        RiskLevel.HIGH: "alto",
        RiskLevel.CRITICAL: "crítico",
    }
    action = prepared.plan.explanation.rstrip(".")
    if prepared.needs_confirmation:
        return f"He dejado listo el plan. El riesgo es {risk_map[prepared.effective_risk]} y necesito tu confirmación antes de seguir."
    return f"Tengo un plan claro: {action}. El riesgo estimado es {risk_map[prepared.effective_risk]}."


def _humanize_policy_blocked(prepared: PreparedAction) -> str:
    preview = f"\n\nIntento de comando: {prepared.command_preview}" if prepared.command_preview else ""
    warnings = "\n".join(f"- {warning}" for warning in prepared.warnings) if prepared.warnings else ""
    warning_block = f"\n\nMotivos de política:\n{warnings}" if warnings else ""
    return (
        "La política de seguridad marcó esta acción como bloqueada. "
        "Puedo ejecutarla solo si tú confirmas explícitamente."
        f"{preview}{warning_block}"
    )


def _plan_payload_from_result(result: InteractionResult) -> dict[str, Any]:
    payload = {
        "last_completed": {
            **result.plan.to_dict(),
            "effective_risk": result.effective_risk.value,
            "warnings": result.warnings,
            "blocked": result.blocked,
            "policy_overridden": result.policy_overridden,
            "command_preview": result.command_preview,
            "assistant_response": result.assistant_response,
        }
    }
    if result.continuation_available and result.continuation_prepared:
        payload["continuation"] = {
            "reason": result.continuation_reason,
            "step": result.continuation_step,
            "next_step": result.continuation_prepared.to_dict(),
            "command_preview": result.continuation_command_preview,
        }
    return payload


def _prepared_requires_sudo_password(prepared: PreparedAction) -> bool:
    if prepared.plan.selected_tool == "tool_package_install":
        return True
    if prepared.plan.selected_tool == "tool_run_shell_command":
        argv = prepared.plan.tool_args.get("argv")
        if isinstance(argv, list) and argv and str(argv[0]) == "sudo":
            return True
    preview = prepared.command_preview or prepared.plan.command_preview or ""
    if isinstance(preview, str) and preview.strip().startswith("sudo "):
        return True
    return False


def _humanize_result(result: InteractionResult) -> str:
    if result.continuation_available:
        next_preview = f"\n\nSiguiente paso previsto: {result.continuation_command_preview}" if result.continuation_command_preview else ""
        return f"Lo último que hice fue: {result.summary}.{next_preview}\n\n{result.continuation_reason}"
    if result.blocked:
        attempted = f"\n\nIntentaba ejecutar: {result.command_preview}" if result.command_preview else ""
        return (
            "No lo ejecuté porque, tal como estaba planteado, chocaba con la política de seguridad."
            f"{attempted}\n\nSi quieres, puedo reformular el plan."
        )
    if result.needs_confirmation and not result.confirmed and not result.executed:
        return "Lo dejé preparado, pero no ejecuté nada. Si quieres continuar, revisa el plan y confirma."
    if result.plan.mode == ExecutionMode.SUGGEST_ONLY or not result.executed and result.plan.selected_tool == "tool_explain_only":
        preview = f"\n\nVista previa: {result.command_preview}" if result.command_preview else ""
        return f"No he ejecutado nada en este paso.{preview}"
    if result.returncode != 0:
        return "No pude completarlo bien. Abre la info técnica y, si quieres, usaré esa salida para seguir depurándolo contigo."

    if result.plan.selected_tool == "tool_system_info" and result.data:
        distribution = result.data.get("distribution", "tu sistema")
        kernel = result.data.get("kernel")
        python_version = result.data.get("python_version")
        machine = result.data.get("machine")
        return f"Ahora mismo estás en {distribution}, con kernel {kernel}, Python {python_version} y arquitectura {machine}."

    if result.plan.selected_tool == "tool_graphical_session_info" and result.data:
        desktop = result.data.get("desktop_environment")
        wm = result.data.get("window_manager")
        session_type = result.data.get("session_type")
        if desktop and wm and session_type:
            return f"Parece que estás usando {desktop} con {wm} sobre {session_type}."
        if desktop and session_type:
            return f"Parece que estás en {desktop} sobre {session_type}."
        if wm:
            return f"El gestor de ventanas que alcanzo a detectar es {wm}."
        return "No veo una sesión gráfica clara desde este proceso."

    if result.summary:
        return f"Listo. {result.summary.rstrip('.') }."
    return "Listo."


def _status_from_result(result: InteractionResult) -> str:
    if result.continuation_available:
        return "Cadena en pausa.\n\nPuedo continuar desde el siguiente paso sin perder el contexto."
    if result.blocked:
        return "Acción bloqueada.\n\nNo se ha ejecutado nada."
    if result.returncode != 0:
        return "La acción terminó con errores.\n\nLa salida técnica queda disponible para seguir depurando."
    if result.policy_overridden:
        return "Terminado con override.\n\nLa acción se ejecutó porque diste confirmación explícita."
    if result.plan.mode == ExecutionMode.SUGGEST_ONLY or not result.executed:
        return "Plan listo.\n\nNo se ha ejecutado nada."
    return "Terminado.\n\nLa acción se ejecutó correctamente."


def _split_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _split_paths(raw: str) -> list[Path]:
    return [Path(item.strip()).expanduser() for item in raw.split(",") if item.strip()]


def _join_paths(paths: list[Path]) -> str:
    return ", ".join(str(path) for path in paths)


def _append_block(current: str, speaker: str, message: str) -> str:
    block = f"{speaker}\n{message}".strip()
    return f"{current}\n\n{block}".strip() if current else block


def _normalize_pasted_prompt_text(text: str) -> str:
    lines = [line.strip() for line in re.split(r"\r\n?|\n", text) if line.strip()]
    normalized = " ".join(lines)
    normalized = re.sub(r"(?i)(https?://[^\s]+)(?=https?://)", r"\1 ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return _dedupe_adjacent_urls(normalized)


def _is_duplicate_paste(
    *,
    previous_text: str,
    previous_at: float,
    candidate_text: str,
    now: float,
    window_seconds: float,
) -> bool:
    return bool(candidate_text) and candidate_text == previous_text and (now - previous_at) <= window_seconds


def _looks_like_recent_duplicate_in_value(
    *,
    value: str,
    selection_start: int,
    candidate_text: str,
    previous_at: float,
    now: float,
    window_seconds: float,
) -> bool:
    if not candidate_text or (now - previous_at) > window_seconds:
        return False
    if selection_start < len(candidate_text):
        return False
    return value[selection_start - len(candidate_text) : selection_start] == candidate_text


def _should_suppress_duplicate_key_stream(
    *,
    character: str,
    now: float,
    suppress_until: float,
    current_stream: str,
) -> bool:
    if now > suppress_until or not current_stream:
        return False
    normalized_char = " " if character.isspace() else character
    if not normalized_char:
        return False
    expected_stream = _consume_leading_spaces(current_stream) if normalized_char != " " else current_stream
    return bool(expected_stream) and normalized_char == expected_stream[0]


def _consume_duplicate_key_stream(*, character: str, stream: str) -> str:
    if not stream:
        return ""
    normalized_char = " " if character.isspace() else character
    if normalized_char != " ":
        stream = _consume_leading_spaces(stream)
    if not stream:
        return ""
    if normalized_char == stream[0]:
        return stream[1:]
    return ""


def _consume_leading_spaces(stream: str) -> str:
    index = 0
    while index < len(stream) and stream[index] == " ":
        index += 1
    return stream[index:]


def _dedupe_adjacent_urls(text: str) -> str:
    tokens = text.split()
    if not tokens:
        return text

    deduped: list[str] = []
    for token in tokens:
        if not deduped:
            deduped.append(token)
            continue
        previous = deduped[-1]
        if _is_url_token(previous) and _is_url_token(token) and _same_host(previous, token):
            merged = _prefer_more_complete_url(previous, token)
            deduped[-1] = merged
            continue
        deduped.append(token)
    return " ".join(deduped)


def _is_url_token(token: str) -> bool:
    return token.startswith("http://") or token.startswith("https://")


def _same_host(left: str, right: str) -> bool:
    try:
        return bool(urlparse(left).netloc) and urlparse(left).netloc.casefold() == urlparse(right).netloc.casefold()
    except ValueError:
        return False


def _prefer_more_complete_url(left: str, right: str) -> str:
    if left == right:
        return left
    if right.startswith(left):
        return right
    if left.startswith(right):
        return left
    return right if len(right) >= len(left) else left


def _update_from_github(
    *,
    repo_url: str,
    app_file: Path,
    timeout: float,
) -> SelfUpdateResult:
    repo_root = _detect_project_root(app_file)
    if repo_root is None:
        return SelfUpdateResult(
            success=False,
            summary="No pude detectar el directorio del proyecto para actualizar.",
            stderr="Project root not found from current installation.",
        )
    if not (repo_root / ".git").exists():
        return SelfUpdateResult(
            success=False,
            summary="Esta instalación no parece provenir de un clon git. No puedo auto-actualizarla.",
            stderr=f"No .git directory found in {repo_root}",
            repo_root=str(repo_root),
        )
    if shutil.which("git") is None:
        return SelfUpdateResult(
            success=False,
            summary="No encontré `git` en el sistema.",
            stderr="git executable not found in PATH.",
            repo_root=str(repo_root),
        )

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    def run_cmd(argv: list[str], *, cmd_timeout: float = timeout) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            argv,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=cmd_timeout,
            check=False,
        )
        _append_command_output(stdout_parts, stderr_parts, argv, completed.stdout, completed.stderr)
        return completed

    remote = run_cmd(["git", "remote", "get-url", "origin"])
    if remote.returncode != 0:
        added = run_cmd(["git", "remote", "add", "origin", repo_url])
        if added.returncode != 0:
            return SelfUpdateResult(
                success=False,
                summary="No pude configurar el remoto `origin`.",
                stdout="\n\n".join(stdout_parts),
                stderr="\n\n".join(stderr_parts),
                repo_root=str(repo_root),
            )
    else:
        current_origin = remote.stdout.strip()
        if current_origin and not _same_repository_remote(current_origin, repo_url):
            changed = run_cmd(["git", "remote", "set-url", "origin", repo_url])
            if changed.returncode != 0:
                return SelfUpdateResult(
                    success=False,
                    summary="No pude actualizar la URL del remoto `origin`.",
                    stdout="\n\n".join(stdout_parts),
                    stderr="\n\n".join(stderr_parts),
                    repo_root=str(repo_root),
                )

    fetched = run_cmd(["git", "fetch", "origin", "--prune"])
    if fetched.returncode != 0:
        return SelfUpdateResult(
            success=False,
            summary="Falló `git fetch` durante la actualización.",
            stdout="\n\n".join(stdout_parts),
            stderr="\n\n".join(stderr_parts),
            repo_root=str(repo_root),
        )

    branch_info = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if branch_info.returncode != 0:
        return SelfUpdateResult(
            success=False,
            summary="No pude detectar la rama actual del repositorio.",
            stdout="\n\n".join(stdout_parts),
            stderr="\n\n".join(stderr_parts),
            repo_root=str(repo_root),
        )
    branch = branch_info.stdout.strip()
    if not branch or branch == "HEAD":
        return SelfUpdateResult(
            success=False,
            summary="El repo está en detached HEAD. Cambia a una rama antes de actualizar.",
            stdout="\n\n".join(stdout_parts),
            stderr="\n\n".join(stderr_parts),
            repo_root=str(repo_root),
        )

    pulled = run_cmd(["git", "pull", "--ff-only", "origin", branch])
    if pulled.returncode != 0:
        return SelfUpdateResult(
            success=False,
            summary=f"Falló `git pull` para la rama `{branch}`.",
            stdout="\n\n".join(stdout_parts),
            stderr="\n\n".join(stderr_parts),
            repo_root=str(repo_root),
        )

    pip_installed = run_cmd(
        [sys.executable, "-m", "pip", "install", "-e", f"{repo_root}[dev]"],
        cmd_timeout=max(timeout, 180.0),
    )
    if pip_installed.returncode != 0:
        return SelfUpdateResult(
            success=False,
            summary="Actualicé git, pero falló la reinstalación editable con pip.",
            stdout="\n\n".join(stdout_parts),
            stderr="\n\n".join(stderr_parts),
            repo_root=str(repo_root),
        )

    return SelfUpdateResult(
        success=True,
        summary=f"Repositorio actualizado desde {repo_url} en la rama `{branch}`.",
        stdout="\n\n".join(stdout_parts),
        stderr="\n\n".join(stderr_parts),
        repo_root=str(repo_root),
    )


def _append_command_output(
    stdout_parts: list[str],
    stderr_parts: list[str],
    argv: list[str],
    stdout: str,
    stderr: str,
) -> None:
    command_line = " ".join(argv)
    if stdout.strip():
        stdout_parts.append(f"$ {command_line}\n{stdout.strip()}")
    else:
        stdout_parts.append(f"$ {command_line}")
    if stderr.strip():
        stderr_parts.append(f"$ {command_line}\n{stderr.strip()}")


def _detect_project_root(app_file: Path) -> Path | None:
    candidates: list[Path] = []
    for candidate in [app_file.parent, *app_file.parents, Path.cwd().resolve()]:
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        if (candidate / ".git").exists() and (candidate / "pyproject.toml").exists():
            return candidate
    for candidate in candidates:
        if (candidate / ".git").exists():
            return candidate
    return None


def _same_repository_remote(left: str, right: str) -> bool:
    return _normalize_repository_identifier(left) == _normalize_repository_identifier(right)


def _normalize_repository_identifier(remote: str) -> str:
    raw = remote.strip()
    if not raw:
        return ""
    if raw.startswith("git@"):
        suffix = raw.split("@", 1)[1]
        host, _, path = suffix.partition(":")
        normalized = f"{host.casefold()}/{path.lstrip('/')}"
    else:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").casefold()
        path = parsed.path.lstrip("/")
        normalized = f"{host}/{path}"
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    return normalized.rstrip("/")


def _format_trace(trace: list[dict[str, object]]) -> str:
    if not trace:
        return "Sin trazas todavía."
    return "\n\n".join(_format_trace_entry(entry) for entry in trace)


def _format_trace_entry(entry: dict[str, object]) -> str:
    lines = [
        f"Paso {entry.get('step')}",
        f"Intent: {entry.get('intent')}",
        f"Tool: {entry.get('tool')}",
        f"Return code: {entry.get('returncode')}",
        f"Resumen: {entry.get('summary')}",
    ]
    if entry.get("command_preview"):
        lines.append(f"Preview: {entry.get('command_preview')}")
    if entry.get("stdout"):
        lines.append(f"STDOUT:\n{entry.get('stdout')}")
    if entry.get("stderr"):
        lines.append(f"STDERR:\n{entry.get('stderr')}")
    return "\n".join(lines)
