from __future__ import annotations

import io
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import Request, urlopen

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
from jarvis.tools.base import run_command, terminate_all_running_commands


UPDATE_REPO_URL = "https://github.com/miangeldev/jarvis"
IMAGE_URL_RE = re.compile(r"https?://[^\s<>\"]+\.(?:png|jpe?g|gif|webp|bmp|svg|avif)(?:\?[^\s<>\"]*)?", re.IGNORECASE)
IMAGE_DOWNLOAD_TIMEOUT_SECONDS = 8.0
IMAGE_DOWNLOAD_MAX_BYTES = 8 * 1024 * 1024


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

    def on_paste(self, event: events.Paste) -> None:
        self._insert_paste_text(event.text)
        event.stop()

    def action_paste(self) -> None:
        clipboard = self.app.clipboard or ""
        self._insert_paste_text(clipboard)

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


class UpdateCheckCompleted(Message):
    def __init__(self, result: "UpdateCheckResult") -> None:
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


@dataclass(slots=True)
class UpdateCheckResult:
    checked: bool
    update_available: bool
    summary: str
    local_ref: str = ""
    remote_ref: str = ""
    branch: str = ""
    repo_root: str = ""
    error: str = ""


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

    .config-help {
        color: #8f8f8f;
        text-style: dim;
        margin: 0 0 0 1;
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
                yield Static("Proveedor remoto para el modelo (normalmente openai-compatible).", classes="config-help")
                yield Static("API key", classes="config-label")
                yield Input(self.config.api_key or "", id="cfg-api-key", password=True, classes="config-input")
                yield Static("Clave usada para autenticar las solicitudes al modelo.", classes="config-help")
                yield Static("Base URL", classes="config-label")
                yield Input(self.config.base_url, id="cfg-base-url", classes="config-input")
                yield Static("Endpoint base de la API compatible con OpenAI.", classes="config-help")
                yield Static("Modelo", classes="config-label")
                yield Input(self.config.model, id="cfg-model", classes="config-input")
                yield Static("Nombre del modelo remoto que planifica y redacta respuestas.", classes="config-help")
                yield Static("Timeout (segundos)", classes="config-label")
                yield Input(str(self.config.timeout), id="cfg-timeout", classes="config-input")
                yield Static("Tiempo máximo para comandos locales y llamadas de red.", classes="config-help")
                yield Static("Shell", classes="config-label")
                yield Input(self.config.shell, id="cfg-shell", classes="config-input")
                yield Static("Shell preferido para operaciones locales y entorno de ejecución.", classes="config-help")
                yield Static("Max chain steps", classes="config-label")
                yield Input(str(self.config.max_chain_steps), id="cfg-max-chain-steps", classes="config-input")
                yield Static("Máximo de pasos encadenados antes de pausar para decisión.", classes="config-help")
                yield Static("Max recovery retries", classes="config-label")
                yield Input(
                    str(self.config.max_failure_recovery_steps),
                    id="cfg-max-failure-recovery-steps",
                    classes="config-input",
                )
                yield Static("Intentos automáticos de recuperación ante fallo por paso.", classes="config-help")
                yield Static("Max replans per task", classes="config-label")
                yield Input(
                    str(self.config.max_replans_per_task),
                    id="cfg-max-replans-per-task",
                    classes="config-input",
                )
                yield Static("Límite de replans para evitar bucles improductivos.", classes="config-help")
                yield Static("Max alternative strategies", classes="config-label")
                yield Input(
                    str(self.config.max_alternative_strategies),
                    id="cfg-max-alternative-strategies",
                    classes="config-input",
                )
                yield Static("Cantidad máxima de estrategias distintas de recuperación.", classes="config-help")
                yield Static("Max phase seconds", classes="config-label")
                yield Input(str(self.config.max_phase_seconds), id="cfg-max-phase-seconds", classes="config-input")
                yield Static("Tiempo máximo de una fase antes de pausar con contexto intacto.", classes="config-help")
                yield Static("Max destructive steps", classes="config-label")
                yield Input(
                    str(self.config.max_destructive_steps_per_chain),
                    id="cfg-max-destructive-steps",
                    classes="config-input",
                )
                yield Static(
                    "Número de pasos alto/crítico consecutivos permitidos antes de pedir continuar.",
                    classes="config-help",
                )
                yield Static("History dir", classes="config-label")
                yield Input(str(self.config.history_dir), id="cfg-history-dir", classes="config-input")
                yield Static("Directorio donde se guarda el historial técnico de interacciones.", classes="config-help")
                yield Static("Allowed directories (separadas por coma)", classes="config-label")
                yield Input(
                    _join_paths(self.config.allowed_directories),
                    id="cfg-allowed-directories",
                    classes="config-input",
                )
                yield Static("Rutas que Jarvis puede leer/escribir sin elevar advertencias.", classes="config-help")
                yield Static("Protected directories (separadas por coma)", classes="config-label")
                yield Input(
                    _join_paths(self.config.protected_directories),
                    id="cfg-protected-directories",
                    classes="config-input",
                )
                yield Static("Rutas sensibles que elevan riesgo o requieren confirmación.", classes="config-help")
                yield Static("Command allowlist (separada por coma)", classes="config-label")
                yield Input(
                    ", ".join(self.config.command_allowlist),
                    id="cfg-command-allowlist",
                    classes="config-input",
                )
                yield Static("Si no está vacía, solo permite prefijos de comando listados.", classes="config-help")
                yield Static("Command denylist (separada por coma)", classes="config-label")
                yield Input(
                    ", ".join(self.config.command_denylist),
                    id="cfg-command-denylist",
                    classes="config-input",
                )
                yield Static("Prefijos bloqueados de forma estricta (ej. rm, dd, reboot).", classes="config-help")
                yield Checkbox("Verbose", value=self.config.verbose, id="cfg-verbose")
                yield Static("Muestra más detalle técnico en modo texto plano.", classes="config-help")
                yield Checkbox("Color", value=self.config.color, id="cfg-color")
                yield Static("Activa color ANSI para mejorar legibilidad en terminal.", classes="config-help")
                yield Checkbox("Lab mode (sin confirmaciones)", value=self.config.lab_mode, id="cfg-lab-mode")
                yield Static(
                    "Modo experimental: ejecuta y continúa pasos sin pedir confirmación manual.",
                    classes="config-help",
                )
                yield Checkbox(
                    "Confirmar barreras duras en lab mode",
                    value=self.config.require_confirmation_for_hard_barriers_in_lab_mode,
                    id="cfg-lab-hard-barriers",
                )
                yield Static(
                    "Incluso en lab mode pedirá confirmación para sudo, borrados e instalaciones.",
                    classes="config-help",
                )
                yield Checkbox(
                    "Confirmar acciones seguras",
                    value=self.config.confirm_safe_actions,
                    id="cfg-confirm-safe-actions",
                )
                yield Static("Pide confirmación incluso para acciones de bajo riesgo.", classes="config-help")
                yield Checkbox("Paranoia mode", value=self.config.paranoia_mode, id="cfg-paranoia-mode")
                yield Static("Eleva sensibilidad de seguridad y reduce tolerancia a riesgo.", classes="config-help")
                yield Checkbox("JSON mode", value=self.config.json_mode, id="cfg-json-mode")
                yield Static("Fuerza respuestas JSON del planificador cuando esté disponible.", classes="config-help")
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
                lab_mode=self.query_one("#cfg-lab-mode", Checkbox).value,
                confirm_safe_actions=self.query_one("#cfg-confirm-safe-actions", Checkbox).value,
                paranoia_mode=self.query_one("#cfg-paranoia-mode", Checkbox).value,
                json_mode=self.query_one("#cfg-json-mode", Checkbox).value,
                require_confirmation_for_hard_barriers_in_lab_mode=self.query_one(
                    "#cfg-lab-hard-barriers", Checkbox
                ).value,
                shell=self.query_one("#cfg-shell", Input).value.strip() or "/bin/bash",
                max_chain_steps=int(self.query_one("#cfg-max-chain-steps", Input).value.strip() or "8"),
                max_failure_recovery_steps=int(
                    self.query_one("#cfg-max-failure-recovery-steps", Input).value.strip() or "3"
                ),
                max_replans_per_task=int(self.query_one("#cfg-max-replans-per-task", Input).value.strip() or "8"),
                max_alternative_strategies=int(
                    self.query_one("#cfg-max-alternative-strategies", Input).value.strip() or "4"
                ),
                max_phase_seconds=float(self.query_one("#cfg-max-phase-seconds", Input).value.strip() or "240.0"),
                max_destructive_steps_per_chain=int(
                    self.query_one("#cfg-max-destructive-steps", Input).value.strip() or "2"
                ),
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

    #update-available {
        display: none;
        border: tall #3b3b3b;
        background: #141414;
        padding: 1;
        margin-bottom: 1;
    }

    #update-available.visible {
        display: block;
    }

    #update-summary {
        color: #c9c9c9;
        margin-bottom: 1;
    }

    #update-actions {
        height: auto;
    }

    #web-image-panel {
        display: none;
        border: tall #3b3b3b;
        background: #141414;
        padding: 1;
        margin-bottom: 1;
    }

    #web-image-panel.visible {
        display: block;
    }

    #web-image-url {
        color: #c9c9c9;
        margin-bottom: 1;
    }

    #web-image-content {
        height: auto;
    }

    .reference-image {
        width: 100%;
        height: auto;
        min-height: 8;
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
        Binding("ctrl+k", "stop_all", "Detener"),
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
        self._stop_epoch = 0
        self.memory = SessionMemory()
        self.include_output_in_next_request = False
        self._chat_text = ""
        self._feedback_text = ""
        self._technical_plan = "Sin plan todavia."
        self._technical_context = "Sin contexto todavía."
        self._technical_trace = "Sin trazas todavia."
        self._technical_stdout = "Sin salida."
        self._technical_stderr = "Sin errores."
        self._image_support_enabled = _textual_image_supported()
        self._update_check_result: UpdateCheckResult | None = None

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
                    with Vertical(id="update-available"):
                        yield Static("Actualización disponible", classes="section-title")
                        yield Static("", id="update-summary")
                        with Horizontal(id="update-actions"):
                            yield Button("Actualizar ahora", id="update-now", variant="primary")
                    with Vertical(id="web-image-panel"):
                        yield Static("Imagen de referencia", classes="section-title")
                        yield Static("", id="web-image-url")
                        with Vertical(id="web-image-content"):
                            yield Static("Sin imagen de referencia.", id="web-image-placeholder")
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
                        yield Button("Detener", id="stop-run", variant="warning")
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
        self._set_update_banner(None)
        self._set_image_reference(None)
        self._feedback("Listo. Puedes preguntarme por el sistema, archivos o tareas de desarrollo.")
        self._check_update_available_request()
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
        elif button_id == "update-now":
            self._feedback("Aplicando actualización desde GitHub…", kind="muted")
            self._update_status("Actualizando Jarvis.\n\nVoy a descargar cambios y reinstalar en editable.")
            self._set_busy(True)
            self._run_self_update(UPDATE_REPO_URL)
        elif button_id == "stop-run":
            self.action_stop_all()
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

    def action_stop_all(self) -> None:
        self._stop_epoch += 1
        self.workers.cancel_all()
        stopped = terminate_all_running_commands()
        self.pending_prepared = None
        self.pending_runtime = None
        self.pending_kind = "confirm"
        self.include_output_in_next_request = False
        self._toggle_confirmation(False)
        self._set_confirmation_labels("Confirmar", "Cancelar")
        self._set_confirmation_hint(
            "Confirmación pendiente: usa botones, Ctrl+Y/Ctrl+N o /confirm /cancel."
        )
        self._set_busy(False)
        if stopped > 0:
            self._feedback(f"Detuve la ejecución. Procesos terminados: {stopped}.", kind="warning")
        else:
            self._feedback("Detuve workers y limpieza de estado. No había procesos activos.", kind="muted")
        self._update_status("Ejecución detenida.\n\nPuedes enviar una nueva instrucción.")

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
        self._stop_epoch += 1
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
        if confirmed:
            self._execute_with_optional_sudo(prepared, runtime, pending_kind=pending_kind)
            return
        self._execute_prepared(prepared, runtime, confirmed=False)

    def _execute_with_optional_sudo(
        self,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        *,
        pending_kind: str,
    ) -> None:
        if _prepared_requires_sudo_password(prepared) and not runtime.sudo_password:
            self._set_busy(False)
            self._feedback("Este paso requiere sudo. Necesito la contraseña para ejecutarlo una sola vez.", kind="muted")
            self.push_screen(
                SudoPasswordScreen(),
                lambda password: self._on_sudo_password_screen_closed(password, prepared, runtime, pending_kind),
            )
            return
        self._set_busy(True)
        self._execute_prepared(prepared, runtime, confirmed=True)

    def _on_sudo_password_screen_closed(
        self,
        password: str | None,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        pending_kind: str,
    ) -> None:
        if password is None:
            if self.config.lab_mode:
                self._set_busy(False)
                self._feedback("Cancelaste la contraseña de sudo. No ejecuté el paso.", kind="warning")
                self._update_status("Ejecución cancelada.\n\nNo se ingresó contraseña para el paso con sudo.")
                return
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
        run_epoch = self._stop_epoch
        result = self.orchestrator.execute(
            prepared,
            runtime,
            confirmed=confirmed,
            progress=lambda payload: self.post_message(ExecutionProgress(payload)),
            should_stop=lambda: self._stop_epoch != run_epoch,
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

    @work(thread=True, exclusive=True, exit_on_error=False)
    def _check_update_available_request(self) -> None:
        result = _check_update_available(
            repo_url=UPDATE_REPO_URL,
            app_file=Path(__file__).resolve(),
            timeout=max(15.0, self.config.timeout * 2),
        )
        self.post_message(UpdateCheckCompleted(result))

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

        lab_mode_candidate = (
            self.config.lab_mode
            and not message.runtime.suggest_only
            and prepared.plan.mode != ExecutionMode.SUGGEST_ONLY
            and prepared.plan.selected_tool != "tool_explain_only"
        )
        if lab_mode_candidate and self.orchestrator.can_auto_confirm(prepared, message.runtime):
            self._feedback("Lab mode activo: ejecutaré el plan sin confirmación manual.", kind="muted")
            if prepared.blocked:
                self._feedback(
                    "La política marcó este paso como bloqueado; aplico override automático por lab mode.",
                    kind="warning",
                )
            self._update_status("Lab mode activo.\n\nEjecuto el plan sin pedir confirmación.")
            self._execute_with_optional_sudo(
                prepared,
                message.runtime,
                pending_kind="policy_override" if prepared.blocked else "confirm",
            )
            return
        if lab_mode_candidate and prepared.needs_confirmation:
            self._feedback(
                "Lab mode está activo, pero este paso cae en una barrera dura y necesita confirmación explícita.",
                kind="warning",
            )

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
            self._feedback(result.continuation_reason, kind="muted")
            if self.config.lab_mode:
                self._feedback("Lab mode activo: continuaré automáticamente con el siguiente paso.", kind="muted")
                self._update_status("Continuación automática.\n\nLab mode está activo y sigo con el siguiente paso.")
                self.call_after_refresh(
                    lambda: self._execute_with_optional_sudo(
                        result.continuation_prepared,
                        result.continuation_runtime,
                        pending_kind="continue",
                    )
                )
            else:
                self.pending_prepared = result.continuation_prepared
                self.pending_runtime = result.continuation_runtime
                self.pending_kind = "continue"
                self._set_confirmation_labels("Continuar", "Detener")
                self._set_confirmation_hint(
                    "Hay más pasos listos. Pulsa Continuar (o Ctrl+Y) para seguir sin perder contexto."
                )
                self._set_busy(False)
                self._toggle_confirmation(True)
                self._update_status(
                    "Cadena en pausa.\n\nPuedo continuar desde el siguiente paso sin perder el contexto."
                )

        assistant_message = result.assistant_response or _humanize_result(result)
        if self.config.lab_mode and result.continuation_available:
            assistant_message = (
                f"{result.summary}\n\nContinúo automáticamente en lab mode con el siguiente paso preparado."
            )
        self._append_assistant_message(assistant_message)
        self._update_technical_outputs(
            plan_text=json.dumps(_plan_payload_from_result(result), ensure_ascii=False, indent=2),
            context_text=json.dumps(self.memory.to_context_dict(), ensure_ascii=False, indent=2),
            trace_text=_format_trace(result.trace),
            stdout=result.stdout or "Sin salida.",
            stderr=result.stderr or "Sin errores.",
        )
        self._maybe_update_reference_image(result)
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
        self._check_update_available_request()

    def on_update_check_completed(self, message: UpdateCheckCompleted) -> None:
        self._update_check_result = message.result
        self._set_update_banner(message.result)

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
            self._sync_text_area("#technical-trace", self._technical_trace, autoscroll=True)

    def _append_user_message(self, message: str) -> None:
        self._chat_text = _append_block(self._chat_text, "Tú", message)
        self._sync_text_area("#conversation-log", self._chat_text, autoscroll=True)

    def _append_assistant_message(self, message: str) -> None:
        self._chat_text = _append_block(self._chat_text, "Jarvis", message)
        self._sync_text_area("#conversation-log", self._chat_text, autoscroll=True)

    def _feedback(self, message: str, *, kind: str = "muted") -> None:
        prefix = "[aviso] " if kind == "warning" else ""
        line = prefix + message
        self._feedback_text = self._feedback_text + ("\n" if self._feedback_text else "") + line
        self._sync_text_area("#feedback-log", self._feedback_text, autoscroll=True)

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
        self._sync_text_area("#technical-trace", self._technical_trace, autoscroll=True)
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
        self.query_one("#update-now", Button).disabled = busy
        self.query_one("#prompt", Input).disabled = busy
        self.query_one("#stop-run", Button).disabled = False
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
        current.lab_mode = config.lab_mode
        current.confirm_safe_actions = config.confirm_safe_actions
        current.paranoia_mode = config.paranoia_mode
        current.json_mode = config.json_mode
        current.require_confirmation_for_hard_barriers_in_lab_mode = (
            config.require_confirmation_for_hard_barriers_in_lab_mode
        )
        current.shell = config.shell
        current.max_chain_steps = config.max_chain_steps
        current.max_failure_recovery_steps = config.max_failure_recovery_steps
        current.max_replans_per_task = config.max_replans_per_task
        current.max_alternative_strategies = config.max_alternative_strategies
        current.max_phase_seconds = config.max_phase_seconds
        current.max_destructive_steps_per_chain = config.max_destructive_steps_per_chain
        current.history_dir = config.history_dir
        current.allowed_directories = config.allowed_directories
        current.protected_directories = config.protected_directories
        current.command_allowlist = config.command_allowlist
        current.command_denylist = config.command_denylist
        self.orchestrator.history.history_dir = current.history_dir
        self.orchestrator.history.history_dir.mkdir(parents=True, exist_ok=True)

    def _sync_text_area(self, selector: str, text: str, *, autoscroll: bool = False) -> None:
        text_area = self.query_one(selector, TextArea)
        text_area.load_text(text)
        line_count = text.count("\n")
        column = len(text.rsplit("\n", 1)[-1]) if text else 0
        text_area.move_cursor((line_count, column))
        if autoscroll:
            try:
                text_area.scroll_end(animate=False)
            except Exception:  # noqa: BLE001
                pass

    def _set_update_banner(self, result: UpdateCheckResult | None) -> None:
        banner = self.query_one("#update-available", Vertical)
        summary = self.query_one("#update-summary", Static)
        if result is None:
            banner.remove_class("visible")
            summary.update("")
            return
        if result.update_available:
            summary.update(result.summary)
            banner.add_class("visible")
            return
        banner.remove_class("visible")
        summary.update("")

    def _maybe_update_reference_image(self, result: InteractionResult) -> None:
        image_urls = _extract_reference_image_urls(result)
        if not image_urls:
            return
        selected = _pick_renderable_reference_image(image_urls)
        if selected is None:
            self._set_image_reference(None)
            first_host = urlparse(image_urls[0]).netloc or "fuente desconocida"
            self._feedback(
                (
                    "Intenté varias imágenes de referencia, pero ninguna fue renderizable "
                    f"(primera fuente: {first_host}). No mostraré panel de imagen en este resultado."
                ),
                kind="warning",
            )
            return
        selected_url, selected_widget = selected
        self._set_image_reference(selected_url, image_widget=selected_widget)

    def _set_image_reference(
        self,
        image_url: str | None,
        *,
        image_widget: object | None = None,
        error_hint: str | None = None,
    ) -> None:
        panel = self.query_one("#web-image-panel", Vertical)
        url_label = self.query_one("#web-image-url", Static)
        content = self.query_one("#web-image-content", Vertical)
        for child in list(content.children):
            child.remove()
        if not image_url:
            panel.remove_class("visible")
            url_label.update("")
            return
        if not self._image_support_enabled:
            panel.remove_class("visible")
            url_label.update("")
            return
        url_label.update(f"Fuente: {image_url}")
        if image_widget is None:
            image_widget = _build_textual_image_widget(image_url)
        if image_widget is not None:
            content.mount(image_widget)
        else:
            content.mount(
                Static(
                    error_hint
                    or "No pude renderizar la imagen en este terminal; dejo la referencia arriba."
                )
            )
        panel.add_class("visible")
        content.refresh(layout=True)
        panel.refresh(layout=True)


def _humanize_prepared(prepared: PreparedAction) -> str:
    risk_map = {
        RiskLevel.LOW: "bajo",
        RiskLevel.MEDIUM: "medio",
        RiskLevel.HIGH: "alto",
        RiskLevel.CRITICAL: "crítico",
    }
    uncertainty = prepared.plan.uncertainty_level.value
    action = (prepared.plan.operational_goal or prepared.plan.explanation).rstrip(".")
    if prepared.needs_confirmation:
        return (
            f"He dejado listo el plan hacia: {action}. "
            f"Riesgo {risk_map[prepared.effective_risk]} con incertidumbre {uncertainty}; "
            "necesito tu confirmación antes de seguir."
        )
    return (
        f"Tengo un plan claro hacia: {action}. "
        f"Riesgo estimado {risk_map[prepared.effective_risk]} e incertidumbre {uncertainty}."
    )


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
            "validation_passed": result.validation_passed,
            "validation_notes": result.validation_notes,
            "failure_type": result.failure_type.value,
            "task_status": result.task_status.value,
            "completion_reason": result.completion_reason,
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
    if result.task_status.value == "partially_resolved":
        return (
            "Avancé la tarea, pero todavía no tengo evidencia completa para marcarla como cerrada. "
            "Si quieres, ejecuto una validación adicional."
        )
    if result.task_status.value == "canceled":
        return "Cancelé este paso y mantuve el contexto para continuar sin perder el hilo."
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
    if result.task_status.value == "partially_resolved":
        return "Resultado parcial.\n\nSe completó parte de la tarea, pero falta validar el cierre."
    if result.task_status.value == "canceled":
        return "Cancelado.\n\nNo se ejecutaron más cambios y el contexto sigue cargado."
    if result.task_status.value == "pending_decision":
        return "Pendiente de decisión.\n\nTengo el siguiente paso listo cuando confirmes."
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
        completed = run_command(
            argv,
            cwd=repo_root,
            timeout=cmd_timeout,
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


def _check_update_available(*, repo_url: str, app_file: Path, timeout: float) -> UpdateCheckResult:
    repo_root = _detect_project_root(app_file)
    if repo_root is None or not (repo_root / ".git").exists():
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            summary="No hay un repositorio git local para verificar actualizaciones automáticas.",
            repo_root=str(repo_root) if repo_root else "",
        )
    if shutil.which("git") is None:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            summary="No encontré `git`; no puedo comprobar actualizaciones.",
            repo_root=str(repo_root),
            error="git executable not found in PATH",
        )

    local_head = run_command(["git", "rev-parse", "HEAD"], cwd=repo_root, timeout=timeout)
    if local_head.returncode != 0:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            summary="No pude leer el commit local para comparar actualizaciones.",
            repo_root=str(repo_root),
            error=local_head.stderr.strip(),
        )
    local_ref = local_head.stdout.strip()

    branch_info = run_command(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, timeout=timeout)
    branch = branch_info.stdout.strip() if branch_info.returncode == 0 else "main"
    if not branch or branch == "HEAD":
        branch = "main"

    remote_ref, used_branch = _resolve_remote_branch_ref(repo_url, branch, timeout=timeout)
    if not remote_ref:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            summary="No pude consultar el remoto para verificar si hay actualización.",
            local_ref=local_ref,
            branch=branch,
            repo_root=str(repo_root),
            error="remote ref not found",
        )

    update_available = remote_ref != local_ref
    if update_available:
        summary = (
            f"Hay cambios nuevos en `{used_branch}`. "
            f"Local: {local_ref[:8]}  Remoto: {remote_ref[:8]}"
        )
    else:
        summary = f"Tu copia local ya está al día en `{used_branch}` ({local_ref[:8]})."

    return UpdateCheckResult(
        checked=True,
        update_available=update_available,
        summary=summary,
        local_ref=local_ref,
        remote_ref=remote_ref,
        branch=used_branch,
        repo_root=str(repo_root),
    )


def _resolve_remote_branch_ref(repo_url: str, branch: str, *, timeout: float) -> tuple[str, str]:
    candidates: list[str] = []
    for candidate in [branch, "main", "master"]:
        cleaned = candidate.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    for candidate in candidates:
        completed = run_command(
            ["git", "ls-remote", repo_url, f"refs/heads/{candidate}"],
            timeout=timeout,
        )
        if completed.returncode != 0:
            continue
        line = completed.stdout.strip().splitlines()
        if not line:
            continue
        first = line[0].split()
        if not first:
            continue
        return first[0].strip(), candidate
    return "", branch


def _textual_image_supported() -> bool:
    return importlib.util.find_spec("textual_image") is not None


def _query_textual_image_protocol_support() -> tuple[bool, bool]:
    if not _textual_image_supported():
        return (False, False)

    stdin = getattr(sys, "stdin", None)
    stdout = getattr(sys, "stdout", None)
    if stdin is None or stdout is None:
        return (False, False)
    if not getattr(stdin, "isatty", lambda: False)() or not getattr(stdout, "isatty", lambda: False)():
        return (False, False)

    try:
        from textual_image.renderable import sixel as sixel_renderable  # type: ignore[import-not-found]
        from textual_image.renderable import tgp as tgp_renderable  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return (False, False)

    tgp_supported = False
    sixel_supported = False

    try:
        tgp_supported = bool(tgp_renderable.query_terminal_support())
    except Exception:  # noqa: BLE001
        pass

    try:
        sixel_supported = bool(sixel_renderable.query_terminal_support())
    except Exception:  # noqa: BLE001
        pass

    return (tgp_supported, sixel_supported)


_TEXTUAL_IMAGE_TGP_SUPPORTED, _TEXTUAL_IMAGE_SIXEL_SUPPORTED = _query_textual_image_protocol_support()


def _terminal_image_protocol_hint() -> str | None:
    term = os.environ.get("TERM", "").casefold()
    term_program = os.environ.get("TERM_PROGRAM", "").casefold()
    colorterm = os.environ.get("COLORTERM", "").casefold()
    blob = f"{term} {term_program} {colorterm}"

    if os.environ.get("KITTY_WINDOW_ID") or "kitty" in blob:
        return "tgp"
    if any(token in blob for token in ("wezterm", "xterm", "konsole", "iterm", "foot", "tmux")):
        return "sixel"
    return None


def _preferred_image_widget_protocols() -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(protocol: str) -> None:
        if protocol in seen:
            return
        seen.add(protocol)
        ordered.append(protocol)

    if _TEXTUAL_IMAGE_TGP_SUPPORTED:
        add("tgp")
    if _TEXTUAL_IMAGE_SIXEL_SUPPORTED:
        add("sixel")

    hint = _terminal_image_protocol_hint()
    if hint == "tgp":
        if "tgp" not in seen and _TEXTUAL_IMAGE_TGP_SUPPORTED:
            add("tgp")
        if "sixel" not in seen and _TEXTUAL_IMAGE_SIXEL_SUPPORTED:
            add("sixel")
    elif hint == "sixel":
        if "sixel" not in seen and _TEXTUAL_IMAGE_SIXEL_SUPPORTED:
            add("sixel")
        if "tgp" not in seen and _TEXTUAL_IMAGE_TGP_SUPPORTED:
            add("tgp")

    for protocol in ("auto", "halfcell", "unicode"):
        add(protocol)
    return ordered


def _load_textual_image_widget_classes() -> dict[str, object] | None:
    try:
        from textual_image.widget import HalfcellImage as TextualHalfcellImageWidget  # type: ignore[import-not-found]
        from textual_image.widget import Image as TextualImageWidget  # type: ignore[import-not-found]
        from textual_image.widget import SixelImage as TextualSixelImageWidget  # type: ignore[import-not-found]
        from textual_image.widget import TGPImage as TextualTGPImageWidget  # type: ignore[import-not-found]
        from textual_image.widget import UnicodeImage as TextualUnicodeImageWidget  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None

    return {
        "auto": TextualImageWidget,
        "tgp": TextualTGPImageWidget,
        "sixel": TextualSixelImageWidget,
        "halfcell": TextualHalfcellImageWidget,
        "unicode": TextualUnicodeImageWidget,
    }


def _fetch_image_bytes(image_url: str) -> bytes | None:
    try:
        request = Request(
            image_url,
            headers={
                "User-Agent": "Jarvis/1.0 (+https://github.com/miangeldev/jarvis)",
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )
        with urlopen(request, timeout=IMAGE_DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310
            content_type = str(response.headers.get("Content-Type", "")).casefold()
            if content_type and not content_type.startswith("image/"):
                return None
            payload = response.read(IMAGE_DOWNLOAD_MAX_BYTES + 1)
    except Exception:  # noqa: BLE001
        return None

    if not payload or len(payload) > IMAGE_DOWNLOAD_MAX_BYTES:
        return None
    return payload


def _resolve_image_source_factory(image_url: str) -> Callable[[], object] | None:
    parsed = urlparse(image_url)
    if parsed.scheme in {"http", "https"}:
        image_bytes = _fetch_image_bytes(image_url)
        if not image_bytes:
            return None
        try:
            from PIL import Image as PILImage  # type: ignore[import-not-found]
        except Exception:  # noqa: BLE001
            return lambda: io.BytesIO(image_bytes)

        def _image_factory() -> object:
            with PILImage.open(io.BytesIO(image_bytes)) as opened_image:
                return opened_image.copy()

        return _image_factory
    if image_url.strip():
        return lambda: image_url
    return None


def _build_textual_image_widget(image_url: str):  # type: ignore[no-untyped-def]
    widget_classes = _load_textual_image_widget_classes()
    if not widget_classes:
        return None

    source_factory = _resolve_image_source_factory(image_url)
    if source_factory is None:
        return None

    for protocol in _preferred_image_widget_protocols():
        widget_class = widget_classes.get(protocol)
        if widget_class is None:
            continue
        try:
            image_widget = widget_class(source_factory(), classes="reference-image")  # type: ignore[misc]
            if hasattr(image_widget, "styles"):
                image_widget.styles.width = "100%"
                image_widget.styles.height = "auto"
                image_widget.styles.min_height = 8
            return image_widget
        except Exception:  # noqa: BLE001
            continue

    try:
        from textual_image.widget import HalfcellImage as TextualHalfcellImageWidget  # type: ignore[import-not-found]

        image_widget = TextualHalfcellImageWidget(source_factory(), classes="reference-image")
        image_widget.styles.width = "100%"
        image_widget.styles.height = "auto"
        image_widget.styles.min_height = 8
        return image_widget
    except Exception:  # noqa: BLE001
        return None


def _extract_reference_image_url(result: InteractionResult) -> str | None:
    urls = _extract_reference_image_urls(result)
    if urls:
        return urls[0]
    return None


def _extract_reference_image_urls(result: InteractionResult) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(url: str) -> None:
        clean = url.strip()
        if not clean or not _looks_like_image_url(clean):
            return
        if clean in seen:
            return
        seen.add(clean)
        candidates.append(clean)

    if isinstance(result.data, dict):
        images = result.data.get("images")
        if isinstance(images, list):
            for image in images:
                if isinstance(image, dict):
                    image_url = str(image.get("url", "")).strip()
                    _add(image_url)
                elif isinstance(image, str):
                    image_url = image.strip()
                    _add(image_url)
    if result.plan.selected_tool == "tool_web_open" and isinstance(result.data, dict):
        content_type = str(result.data.get("content_type", "")).casefold()
        if content_type.startswith("image/"):
            page_url = str(result.data.get("url", "")).strip()
            _add(page_url)
    sources: list[str] = []
    sources.extend(_iter_text_values(result.data))
    sources.extend(_iter_text_values(result.plan.tool_args))
    for trace_entry in result.trace:
        sources.extend(_iter_text_values(trace_entry))
    sources.append(result.stdout)
    sources.append(result.assistant_response)
    sources.append(result.summary)
    for source in sources:
        if not source:
            continue
        for match in IMAGE_URL_RE.finditer(source):
            _add(match.group(0))
    return candidates


def _pick_renderable_reference_image(
    image_urls: list[str],
    *,
    builder: Callable[[str], object | None] | None = None,
    max_candidates: int = 8,
) -> tuple[str, object] | None:
    if not image_urls:
        return None
    build = builder or _build_textual_image_widget
    limit = max(1, max_candidates)
    for candidate in image_urls[:limit]:
        widget = build(candidate)
        if widget is not None:
            return candidate, widget
    return None


def _iter_text_values(value: Any) -> list[str]:
    items: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if text:
            items.append(text[:5000])
        return items
    if isinstance(value, dict):
        for nested in value.values():
            items.extend(_iter_text_values(nested))
        return items
    if isinstance(value, list):
        for nested in value:
            items.extend(_iter_text_values(nested))
        return items
    return items


def _looks_like_image_url(url: str) -> bool:
    return bool(IMAGE_URL_RE.search(url))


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
        f"Task status: {entry.get('task_status')}",
        f"Failure type: {entry.get('failure_type')}",
        f"Validation: {entry.get('validation_passed')}",
        f"Resumen: {entry.get('summary')}",
    ]
    if entry.get("command_preview"):
        lines.append(f"Preview: {entry.get('command_preview')}")
    if entry.get("stdout"):
        lines.append(f"STDOUT:\n{entry.get('stdout')}")
    if entry.get("stderr"):
        lines.append(f"STDERR:\n{entry.get('stderr')}")
    return "\n".join(lines)
