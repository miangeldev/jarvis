from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.core import ExecutionMode, Orchestrator, RuntimeOptions, SessionMemory
from jarvis.core.models import InteractionResult
from jarvis.llm import LLMClientError
from jarvis.security import PolicyDecision


RESET = "\033[0m"
COLORS = {
    "title": "\033[1;36m",
    "label": "\033[1;33m",
    "success": "\033[1;32m",
    "warning": "\033[1;31m",
    "muted": "\033[2m",
}


def run_plain(
    orchestrator: Orchestrator,
    config: AppConfig,
    *,
    cwd: Path,
    message_parts: list[str],
    assume_yes: bool,
    suggest_only: bool,
    verbose: bool,
) -> int:
    session_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    history: list[InteractionResult] = []
    memory = SessionMemory()
    if message_parts:
        message = " ".join(message_parts).strip()
        if not message:
            return 0
        try:
            result = orchestrator.handle(
                message,
                RuntimeOptions(
                    cwd=cwd,
                    assume_yes=assume_yes,
                    suggest_only=suggest_only,
                    session_id=session_id,
                    conversation_context=memory.context_for_request(message, cwd),
                    follow_up_context=_build_follow_up_context(history),
                ),
            )
        except LLMClientError as exc:
            print(f"LLM error: {exc}")
            return 1
        cwd = _apply_result_side_effects(cwd, memory, result)
        memory.remember_turn(message, result, cwd)
        history.append(result)
        _print_result(result, config.color, verbose)
        cwd, result = _continue_chain_if_requested(
            orchestrator,
            result,
            cwd=cwd,
            memory=memory,
            history=history,
            use_color=config.color,
            verbose=verbose,
        )
        return 0 if result.returncode == 0 else result.returncode
    return _run_repl(orchestrator, cwd, assume_yes, suggest_only, config.color, verbose, session_id, history, memory)


def _run_repl(
    orchestrator: Orchestrator,
    cwd: Path,
    assume_yes: bool,
    suggest_only: bool,
    use_color: bool,
    verbose: bool,
    session_id: str,
    history: list[InteractionResult],
    memory: SessionMemory,
) -> int:
    _print_line("Jarvis REPL. Usa /exit para salir.", "title", use_color)
    while True:
        try:
            message = input("jarvis> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130

        if not message:
            continue
        if message in {"exit", "quit", "/exit", "/quit"}:
            return 0
        if message in {"/help", "help"}:
            _print_help(use_color)
            continue

        try:
            result = orchestrator.handle(
                message,
                RuntimeOptions(
                    cwd=cwd,
                    assume_yes=assume_yes,
                    suggest_only=suggest_only,
                    session_id=session_id,
                    conversation_context=memory.context_for_request(message, cwd),
                    follow_up_context=_build_follow_up_context(history),
                ),
            )
        except LLMClientError as exc:
            _print_line(f"LLM error: {exc}", "warning", use_color)
            continue
        cwd = _apply_result_side_effects(cwd, memory, result)
        memory.remember_turn(message, result, cwd)
        history.append(result)
        history[:] = history[-6:]
        _print_result(result, use_color, verbose)
        cwd, _ = _continue_chain_if_requested(
            orchestrator,
            result,
            cwd=cwd,
            memory=memory,
            history=history,
            use_color=use_color,
            verbose=verbose,
        )


def confirm_execution(plan, decision: PolicyDecision, preview: str | None) -> bool:
    print()
    print("Confirmation required.")
    print(f"Intent: {plan.intent}")
    print(f"Risk: {decision.effective_risk.value}")
    if decision.blocked:
        print("Policy: esta acción fue marcada como bloqueada por seguridad.")
    if preview:
        print(f"Preview: {preview}")
    if decision.warnings:
        print("Warnings:")
        for warning in decision.warnings:
            print(f"- {warning}")
    question = "Execute anyway? [y/N]: " if decision.blocked else "Execute? [y/N]: "
    reply = input(question).strip().lower()
    return reply in {"y", "yes", "s", "si"}


def _build_follow_up_context(history: list[InteractionResult]) -> list[dict[str, object]]:
    if not history:
        return []
    context: list[dict[str, object]] = []
    for item in history[-2:]:
        context.append(
            {
                "intent": item.plan.intent,
                "tool": item.plan.selected_tool,
                "summary": item.summary,
                "returncode": item.returncode,
            }
        )
    last = history[-1]
    context.append(last.to_follow_up_context())
    return context[-4:]


def _continue_chain_if_requested(
    orchestrator: Orchestrator,
    result: InteractionResult,
    *,
    cwd: Path,
    memory: SessionMemory,
    history: list[InteractionResult],
    use_color: bool,
    verbose: bool,
) -> tuple[Path, InteractionResult]:
    current = result
    current_cwd = cwd
    auto_continue = orchestrator.policy.config.lab_mode
    while current.continuation_available and current.continuation_prepared and current.continuation_runtime:
        _print_line("Continuación", "title", use_color)
        print(current.continuation_reason)
        if current.continuation_command_preview:
            _print_kv("Siguiente paso", current.continuation_command_preview, use_color)
        can_auto = auto_continue and orchestrator.can_auto_confirm(
            current.continuation_prepared,
            current.continuation_runtime,
        )
        if can_auto:
            _print_line("Lab mode activo: continúo automáticamente sin confirmación.", "muted", use_color)
        else:
            reply = input("Continuar? [Y/n]: ").strip().lower()
            if reply not in {"", "y", "yes", "s", "si"}:
                print()
                return current_cwd, current

        next_result = orchestrator.execute(
            current.continuation_prepared,
            current.continuation_runtime,
            confirmed=True,
        )
        current_cwd = _apply_result_side_effects(current_cwd, memory, next_result)
        memory.remember_turn(next_result.plan.user_message, next_result, current_cwd)
        history.append(next_result)
        history[:] = history[-6:]
        print()
        _print_result(next_result, use_color, verbose)
        current = next_result
    return current_cwd, current


def _apply_result_side_effects(cwd: Path, memory: SessionMemory, result: InteractionResult) -> Path:
    working_directory = result.data.get("working_directory") if isinstance(result.data, dict) else None
    if isinstance(working_directory, str) and working_directory.strip():
        new_cwd = Path(working_directory).expanduser().resolve()
        memory.active_path = str(new_cwd)
        memory.active_project_name = new_cwd.name
        memory.project_aliases[new_cwd.name.casefold()] = str(new_cwd)
        return new_cwd
    return cwd


def _print_result(result: InteractionResult, use_color: bool, verbose: bool) -> None:
    if result.assistant_response:
        _print_line("Jarvis", "title", use_color)
        print(result.assistant_response)
        print()

    _print_line("Plan", "title", use_color)
    _print_kv("Intent", result.plan.intent, use_color)
    _print_kv("Risk", result.effective_risk.value, use_color)
    _print_kv("Mode", result.plan.mode.value, use_color)
    _print_kv("Tool", result.plan.selected_tool, use_color)
    _print_kv("Confirmation", "yes" if result.needs_confirmation else "no", use_color)
    _print_kv("Explanation", result.plan.explanation, use_color)
    if result.command_preview:
        _print_kv("Preview", result.command_preview, use_color)
    if result.plan.proposed_steps:
        _print_line("Steps", "label", use_color)
        for step in result.plan.proposed_steps:
            print(f"- {step}")
    if result.warnings:
        _print_line("Warnings", "warning", use_color)
        for warning in result.warnings:
            print(f"- {warning}")

    print()
    _print_line("Result", "title", use_color)
    _print_kv("Summary", result.summary, use_color)
    _print_kv("Executed", "yes" if result.executed else "no", use_color)
    _print_kv("Task status", result.task_status.value, use_color)
    if result.failure_type.value != "none":
        _print_kv("Failure type", result.failure_type.value, use_color)
    if result.policy_overridden or result.blocked:
        _print_kv("Policy override", "yes" if result.policy_overridden else "no", use_color)
    _print_kv("Return code", str(result.returncode), use_color)
    if result.stdout and (verbose or result.executed or result.plan.mode == ExecutionMode.INFO):
        _print_block("STDOUT", result.stdout, use_color)
    if result.stderr:
        _print_block("STDERR", result.stderr, use_color)
    if result.continuation_available and result.continuation_prepared:
        print()
        _print_line("Siguiente paso", "title", use_color)
        _print_kv("Intent", result.continuation_prepared.plan.intent, use_color)
        _print_kv("Risk", result.continuation_prepared.effective_risk.value, use_color)
        _print_kv("Tool", result.continuation_prepared.plan.selected_tool, use_color)
        _print_kv("Confirmation", "yes" if result.continuation_prepared.needs_confirmation else "no", use_color)
        _print_kv("Explanation", result.continuation_prepared.plan.explanation, use_color)
        if result.continuation_prepared.command_preview:
            _print_kv("Preview", result.continuation_prepared.command_preview, use_color)
    print()


def _print_help(use_color: bool) -> None:
    _print_line("Comandos internos", "title", use_color)
    print("- /help: muestra esta ayuda")
    print("- /exit: salir del REPL")
    print("- Tambien puedes ejecutar: jarvis --plain \"revisa el uso de disco\"")
    print()


def _print_kv(label: str, value: str, use_color: bool) -> None:
    prefix = _style(f"{label}:", "label", use_color)
    print(f"{prefix} {value}")


def _print_block(title: str, content: str, use_color: bool) -> None:
    _print_line(title, "label", use_color)
    print(content.rstrip())


def _print_line(text: str, kind: str, use_color: bool) -> None:
    print(_style(text, kind, use_color))


def _style(text: str, kind: str, use_color: bool) -> str:
    if not use_color:
        return text
    return f"{COLORS[kind]}{text}{RESET}"
