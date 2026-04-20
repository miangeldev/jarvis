from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from jarvis.cli.plain import confirm_execution, run_plain
from jarvis.config import load_config, resolve_config_path
from jarvis.core import Orchestrator
from jarvis.core.history import HistoryLogger
from jarvis.llm import LLMClientError, OpenAICompatibleClient, RemotePlanner, RemoteResponder
from jarvis.security import SecurityPolicy
from jarvis.tools import build_registry
from jarvis.tui import JarvisTextualApp


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    if args.no_color:
        config.color = False
    if args.verbose:
        config.verbose = True

    registry = build_registry()
    client = OpenAICompatibleClient(config)
    planner = RemotePlanner(client, registry, config)
    responder = RemoteResponder(client, registry)
    history = HistoryLogger(config.history_dir)
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(planner, registry, policy, history, confirm_execution, responder=responder)
    cwd = Path(args.cwd or os.getcwd()).resolve()

    if args.plain:
        try:
            return run_plain(
                orchestrator,
                config,
                cwd=cwd,
                message_parts=list(args.message),
                assume_yes=args.yes,
                suggest_only=args.suggest_only,
                verbose=config.verbose,
            )
        except LLMClientError as exc:
            print(f"LLM error: {exc}")
            return 1

    app = JarvisTextualApp(
        orchestrator,
        config=config,
        config_path=config_path,
        cwd=cwd,
        assume_yes=args.yes,
        suggest_only=args.suggest_only,
        initial_message=" ".join(args.message).strip() or None,
    )
    app.run()
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Asistente local para Linux basado en LLM remoto.")
    parser.add_argument("message", nargs="*", help="Instruccion en lenguaje natural.")
    parser.add_argument("-c", "--config", type=Path, help="Ruta alternativa al config.toml.")
    parser.add_argument("--cwd", type=Path, help="Directorio de trabajo a usar.")
    parser.add_argument("--yes", action="store_true", help="Autoacepta solo confirmaciones de bajo o medio riesgo.")
    parser.add_argument("--suggest-only", action="store_true", help="Nunca ejecuta, solo planifica.")
    parser.add_argument("--plain", action="store_true", help="Usa la interfaz de texto simple en lugar de Textual.")
    parser.add_argument("--no-color", action="store_true", help="Desactiva colores ANSI en modo plano.")
    parser.add_argument("--verbose", action="store_true", help="Muestra stdout y stderr completos en modo plano.")
    return parser.parse_args(argv)
