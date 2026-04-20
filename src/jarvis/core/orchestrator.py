from __future__ import annotations

from dataclasses import replace
from typing import Callable

from jarvis.core.history import HistoryLogger
from jarvis.core.memory import SessionMemory
from jarvis.core.models import (
    ActionPlan,
    ExecutionMode,
    InteractionResult,
    PreparedAction,
    RiskLevel,
    RuntimeOptions,
)
from jarvis.llm.planner import Planner
from jarvis.llm.responder import Responder
from jarvis.security.policy import PolicyDecision, SecurityPolicy
from jarvis.tools.base import ToolRegistry, ToolRuntime

ConfirmationHandler = Callable[[ActionPlan, PolicyDecision, str | None], bool]
ProgressHandler = Callable[[dict[str, object]], None]
MAX_CHAIN_STEPS = 6
MAX_FAILURE_RECOVERY_STEPS = 2


class Orchestrator:
    def __init__(
        self,
        planner: Planner,
        registry: ToolRegistry,
        policy: SecurityPolicy,
        history: HistoryLogger,
        confirm: ConfirmationHandler,
        responder: Responder | None = None,
    ) -> None:
        self.planner = planner
        self.registry = registry
        self.policy = policy
        self.history = history
        self.confirm = confirm
        self.responder = responder

    def prepare(self, user_message: str, runtime: RuntimeOptions) -> PreparedAction:
        plan = self.planner.plan(user_message, runtime)
        tool = self.registry.get(plan.selected_tool)
        try:
            preview = (
                tool.preview(plan.tool_args, ToolRuntime(runtime.cwd, self.policy.config))
                if tool
                else plan.command_preview
            )
        except Exception:  # noqa: BLE001
            preview = plan.command_preview
        decision = self.policy.evaluate(plan, runtime)
        return PreparedAction(
            plan=plan,
            effective_risk=decision.effective_risk,
            needs_confirmation=decision.needs_confirmation,
            warnings=decision.warnings,
            blocked=decision.blocked,
            command_preview=preview,
        )

    def execute(
        self,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        confirmed: bool = True,
        progress: ProgressHandler | None = None,
    ) -> InteractionResult:
        trace: list[dict[str, object]] = []
        current_runtime = runtime
        current_prepared = prepared
        current_confirmed = confirmed
        failure_recovery_attempts = 0
        last_interaction: InteractionResult | None = None

        for iteration in range(MAX_CHAIN_STEPS):
            step_number = iteration + 1
            if progress is not None:
                progress(
                    {
                        "stage": "step_start",
                        "step": step_number,
                        "intent": current_prepared.plan.intent,
                        "tool": current_prepared.plan.selected_tool,
                        "explanation": current_prepared.plan.explanation,
                        "command_preview": current_prepared.command_preview,
                    }
                )
            interaction = self._execute_single(
                current_prepared,
                current_runtime,
                current_confirmed,
                allow_policy_override=current_prepared.blocked and current_confirmed,
            )
            last_interaction = interaction
            trace_entry = self._trace_entry(interaction, step_number)
            trace.append(trace_entry)
            if progress is not None:
                progress(
                    {
                        "stage": "step_done",
                        "step": step_number,
                        "intent": interaction.plan.intent,
                        "tool": interaction.plan.selected_tool,
                        "summary": interaction.summary,
                        "returncode": interaction.returncode,
                        "task_complete": interaction.plan.task_complete,
                        "trace_entry": trace_entry,
                    }
                )

            continue_after_success = (
                current_confirmed
                and interaction.executed
                and interaction.returncode == 0
                and not interaction.blocked
                and not interaction.plan.task_complete
            )
            continue_after_failure = self._should_retry_failed_step(
                interaction=interaction,
                runtime=current_runtime,
                failure_recovery_attempts=failure_recovery_attempts,
            )
            should_continue = continue_after_success or continue_after_failure
            if not should_continue:
                interaction.trace = trace
                interaction.assistant_response = self._compose_response(interaction)
                self._log_interaction(interaction, runtime)
                return interaction

            if progress is not None:
                if continue_after_failure:
                    retry_number = failure_recovery_attempts + 1
                    summary = (
                        f"Paso {step_number} falló (exit {interaction.returncode}). "
                        f"Intentaré una alternativa automática ({retry_number}/{MAX_FAILURE_RECOVERY_STEPS})."
                    )
                else:
                    summary = "Paso completado. Voy a planificar el siguiente para cerrar la tarea."
                progress(
                    {
                        "stage": "replan",
                        "step": step_number,
                        "summary": summary,
                    }
                )

            next_memory = SessionMemory.from_context_dict(current_runtime.conversation_context)
            next_memory.remember_turn(interaction.plan.user_message, interaction, current_runtime.cwd)
            next_follow_up_context = [*current_runtime.follow_up_context, interaction.to_follow_up_context()]
            if continue_after_failure:
                failure_recovery_attempts += 1
                next_follow_up_context.append(
                    {
                        "hint": "automatic_recovery_retry",
                        "attempt": failure_recovery_attempts,
                        "max_attempts": MAX_FAILURE_RECOVERY_STEPS,
                        "last_returncode": interaction.returncode,
                        "last_summary": interaction.summary,
                    }
                )
            else:
                failure_recovery_attempts = 0
            next_runtime = RuntimeOptions(
                cwd=current_runtime.cwd,
                assume_yes=current_runtime.assume_yes,
                suggest_only=current_runtime.suggest_only,
                conversation_context=next_memory.to_context_dict(),
                follow_up_context=next_follow_up_context[-6:],
                session_id=current_runtime.session_id,
            )
            next_prepared = self.prepare(interaction.plan.user_message, next_runtime)
            next_confirmed = not next_prepared.needs_confirmation or (
                next_runtime.assume_yes and next_prepared.effective_risk in {RiskLevel.LOW, RiskLevel.MEDIUM}
            )
            if progress is not None:
                progress(
                    {
                        "stage": "next_plan",
                        "step": step_number + 1,
                        "intent": next_prepared.plan.intent,
                        "tool": next_prepared.plan.selected_tool,
                        "needs_confirmation": next_prepared.needs_confirmation,
                        "command_preview": next_prepared.command_preview,
                    }
                )
            if next_prepared.needs_confirmation and not next_confirmed:
                paused = self._pause_after_step(
                    interaction=interaction,
                    trace=trace,
                    next_prepared=next_prepared,
                    next_runtime=next_runtime,
                    step_number=step_number + 1,
                    reason="Necesito tu confirmación para el siguiente paso antes de continuar.",
                )
                if progress is not None:
                    progress(
                        {
                            "stage": "awaiting_confirmation",
                            "step": step_number + 1,
                            "intent": next_prepared.plan.intent,
                            "tool": next_prepared.plan.selected_tool,
                            "summary": paused.continuation_reason,
                            "trace_entry": self._continuation_trace_entry(next_prepared, step_number + 1),
                        }
                    )
                self._log_interaction(paused, runtime)
                return paused

            current_runtime = next_runtime
            current_prepared = next_prepared
            current_confirmed = next_confirmed

        if last_interaction is None:
            exhausted = self._execute_single(
                current_prepared,
                current_runtime,
                current_confirmed,
                allow_policy_override=current_prepared.blocked and current_confirmed,
            )
            exhausted.summary = "No steps were executed."
            exhausted.assistant_response = self._compose_response(exhausted)
            self._log_interaction(exhausted, runtime)
            return exhausted

        paused = self._pause_after_step(
            interaction=last_interaction,
            trace=trace,
            next_prepared=current_prepared,
            next_runtime=current_runtime,
            step_number=len(trace) + 1,
            reason=(
                f"He pausado la cadena tras {MAX_CHAIN_STEPS} pasos para no seguir indefinidamente. "
                "Si confirmas, continúo desde el siguiente paso sin perder el contexto."
            ),
        )
        if progress is not None:
            progress(
                {
                    "stage": "awaiting_continue",
                    "step": len(trace) + 1,
                    "intent": current_prepared.plan.intent,
                    "tool": current_prepared.plan.selected_tool,
                    "summary": paused.continuation_reason,
                    "trace_entry": self._continuation_trace_entry(current_prepared, len(trace) + 1),
                }
            )
        self._log_interaction(paused, runtime)
        return paused

    def handle(self, user_message: str, runtime: RuntimeOptions) -> InteractionResult:
        prepared = self.prepare(user_message, runtime)
        if runtime.suggest_only or prepared.plan.mode == ExecutionMode.SUGGEST_ONLY:
            return self.execute(prepared, runtime, confirmed=False)

        if prepared.blocked:
            confirmed = self._confirm_if_needed(
                prepared.plan,
                PolicyDecision(
                    effective_risk=prepared.effective_risk,
                    needs_confirmation=True,
                    blocked=True,
                    warnings=prepared.warnings,
                ),
                prepared.command_preview,
                runtime,
            )
            return self.execute(prepared, runtime, confirmed=confirmed)

        confirmed = self._confirm_if_needed(
            prepared.plan,
            PolicyDecision(
                effective_risk=prepared.effective_risk,
                needs_confirmation=prepared.needs_confirmation,
                blocked=prepared.blocked,
                warnings=prepared.warnings,
            ),
            prepared.command_preview,
            runtime,
        )
        return self.execute(prepared, runtime, confirmed=confirmed)

    def _confirm_if_needed(
        self,
        plan: ActionPlan,
        decision: PolicyDecision,
        preview: str | None,
        runtime: RuntimeOptions,
    ) -> bool:
        if decision.blocked:
            return self.confirm(plan, decision, preview)
        if not decision.needs_confirmation:
            return True
        if runtime.assume_yes and decision.effective_risk in {RiskLevel.LOW, RiskLevel.MEDIUM}:
            return True
        return self.confirm(plan, decision, preview)

    def _log_interaction(self, interaction: InteractionResult, runtime: RuntimeOptions) -> None:
        self.history.append(
            {
                "session_id": runtime.session_id,
                "cwd": runtime.cwd,
                "plan": interaction.plan.to_dict(),
                "effective_risk": interaction.effective_risk.value,
                "needs_confirmation": interaction.needs_confirmation,
                "warnings": interaction.warnings,
                "executed": interaction.executed,
                "confirmed": interaction.confirmed,
                "blocked": interaction.blocked,
                "policy_overridden": interaction.policy_overridden,
                "summary": interaction.summary,
                "stdout": interaction.stdout[:4000],
                "stderr": interaction.stderr[:4000],
                "returncode": interaction.returncode,
                "command_preview": interaction.command_preview,
                "data": interaction.data,
                "assistant_response": interaction.assistant_response,
                "trace": interaction.trace,
                "continuation_available": interaction.continuation_available,
                "continuation_reason": interaction.continuation_reason,
                "continuation_command_preview": interaction.continuation_command_preview,
                "continuation_step": interaction.continuation_step,
            }
        )

    def _execute_single(
        self,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        confirmed: bool,
        *,
        allow_policy_override: bool = False,
    ) -> InteractionResult:
        plan = prepared.plan
        tool = self.registry.get(plan.selected_tool)

        executed = False
        was_confirmed = confirmed
        policy_overridden = bool(prepared.blocked and allow_policy_override and was_confirmed)
        blocked = bool(prepared.blocked and was_confirmed and not policy_overridden)
        summary = "Plan generated."
        stdout = ""
        stderr = ""
        returncode = 0
        data: dict[str, object] = {}

        if runtime.suggest_only:
            summary = "Execution skipped because --suggest-only is enabled."
        elif not was_confirmed:
            summary = "Execution canceled by user."
        elif blocked:
            summary = "Execution blocked by security policy."
            returncode = 1
        elif plan.mode == ExecutionMode.SUGGEST_ONLY or plan.selected_tool == "tool_explain_only":
            summary = "No execution requested by the plan."
        else:
            executed = True
            try:
                result = (
                    tool.run(
                        plan.tool_args,
                        ToolRuntime(runtime.cwd, self.policy.config, sudo_password=runtime.sudo_password),
                    )
                    if tool
                    else None
                )
                if result is None:
                    summary = "Planner selected no executable tool."
                    returncode = 1
                else:
                    summary = result.summary
                    stdout = result.stdout
                    stderr = result.stderr
                    returncode = result.returncode
                    data = result.data
            except Exception as exc:  # noqa: BLE001
                summary = f"Execution failed: {exc}"
                stderr = str(exc)
                returncode = 1

        return InteractionResult(
            plan=plan,
            effective_risk=prepared.effective_risk,
            needs_confirmation=prepared.needs_confirmation,
            warnings=prepared.warnings,
            executed=executed,
            confirmed=was_confirmed,
            blocked=blocked,
            summary=summary,
            policy_overridden=policy_overridden,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            command_preview=prepared.command_preview,
            data=data,
        )

    def _trace_entry(self, interaction: InteractionResult, step_number: int) -> dict[str, object]:
        return {
            "step": step_number,
            "intent": interaction.plan.intent,
            "tool": interaction.plan.selected_tool,
            "task_complete": interaction.plan.task_complete,
            "executed": interaction.executed,
            "confirmed": interaction.confirmed,
            "blocked": interaction.blocked,
            "policy_overridden": interaction.policy_overridden,
            "summary": interaction.summary,
            "command_preview": interaction.command_preview,
            "returncode": interaction.returncode,
            "stdout": interaction.stdout[:2000],
            "stderr": interaction.stderr[:2000],
        }

    def _continuation_trace_entry(self, prepared: PreparedAction, step_number: int) -> dict[str, object]:
        return {
            "step": step_number,
            "intent": prepared.plan.intent,
            "tool": prepared.plan.selected_tool,
            "task_complete": prepared.plan.task_complete,
            "executed": False,
            "confirmed": False,
            "blocked": prepared.blocked,
            "summary": "Paso preparado y pendiente de continuación.",
            "command_preview": prepared.command_preview,
            "returncode": 0,
            "stdout": "",
            "stderr": "",
        }

    def _pause_after_step(
        self,
        *,
        interaction: InteractionResult,
        trace: list[dict[str, object]],
        next_prepared: PreparedAction,
        next_runtime: RuntimeOptions,
        step_number: int,
        reason: str,
    ) -> InteractionResult:
        paused = replace(
            interaction,
            trace=list(trace),
            continuation_available=True,
            continuation_reason=reason,
            continuation_command_preview=next_prepared.command_preview,
            continuation_step=step_number,
            continuation_prepared=next_prepared,
            continuation_runtime=next_runtime,
        )
        paused.assistant_response = self._compose_response(paused)
        return paused

    def _should_retry_failed_step(
        self,
        *,
        interaction: InteractionResult,
        runtime: RuntimeOptions,
        failure_recovery_attempts: int,
    ) -> bool:
        if failure_recovery_attempts >= MAX_FAILURE_RECOVERY_STEPS:
            return False
        if runtime.suggest_only:
            return False
        if interaction.plan.mode == ExecutionMode.SUGGEST_ONLY:
            return False
        if not interaction.executed:
            return False
        if interaction.blocked:
            return False
        if interaction.returncode == 0:
            return False
        if interaction.plan.selected_tool == "tool_explain_only":
            return False
        return True

    def _compose_response(self, interaction: InteractionResult) -> str:
        if self.responder is not None:
            try:
                return self.responder.compose(interaction)
            except Exception:  # noqa: BLE001
                pass
        return self._fallback_response(interaction)

    def _fallback_response(self, interaction: InteractionResult) -> str:
        if interaction.continuation_available:
            next_preview = (
                f" El siguiente paso previsto es: {interaction.continuation_command_preview}."
                if interaction.continuation_command_preview
                else ""
            )
            return (
                f"Lo último que hice fue: {interaction.summary}.{next_preview} "
                f"{interaction.continuation_reason}"
            )
        if interaction.policy_overridden and interaction.returncode == 0:
            return f"Ejecuté la acción tras tu confirmación explícita y terminó bien: {interaction.summary}."
        if interaction.blocked:
            attempted = f" Intentaba ejecutar: {interaction.command_preview}." if interaction.command_preview else ""
            return (
                "No la ejecuté porque la política de seguridad la bloqueó y no hubo override."
                f"{attempted} Si quieres, la replanteo."
            )
        if interaction.needs_confirmation and not interaction.confirmed and not interaction.executed:
            return "Dejé el plan preparado, pero no ejecuté nada todavía."
        if interaction.returncode != 0:
            return "La acción no terminó bien. Puedes abrir la salida técnica y sigo desde ahí."
        if interaction.plan.selected_tool == "tool_system_info" and interaction.data:
            distribution = interaction.data.get("distribution", "tu sistema")
            kernel = interaction.data.get("kernel")
            python_version = interaction.data.get("python_version")
            machine = interaction.data.get("machine")
            return f"Estás en {distribution}, con kernel {kernel}, Python {python_version} y arquitectura {machine}."
        if interaction.plan.selected_tool == "tool_graphical_session_info" and interaction.data:
            desktop = interaction.data.get("desktop_environment")
            wm = interaction.data.get("window_manager")
            session_type = interaction.data.get("session_type")
            if desktop and wm and session_type:
                return f"Estás usando {desktop} con {wm} sobre {session_type}."
            if desktop:
                return f"El entorno de escritorio que detecto es {desktop}."
            if wm:
                return f"El gestor de ventanas que detecto es {wm}."
        if interaction.plan.selected_tool == "tool_time_info" and interaction.data:
            return (
                f"Son las {interaction.data.get('time')} del {interaction.data.get('date')} "
                f"en la zona {interaction.data.get('timezone')}."
            )
        if interaction.plan.selected_tool == "tool_set_working_directory" and interaction.data:
            return f"He fijado el directorio de trabajo en {interaction.data.get('working_directory')}."
        if interaction.plan.selected_tool == "tool_project_inspect" and interaction.data:
            return str(interaction.data.get("analysis_summary") or interaction.summary)
        if interaction.plan.selected_tool == "tool_markdown_write" and interaction.data:
            return f"He escrito la documentación en {interaction.data.get('written_file')}."
        if interaction.plan.selected_tool == "tool_web_search" and interaction.data:
            results = interaction.data.get("results", [])
            if isinstance(results, list) and results:
                top = []
                for item in results[:3]:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title", "Resultado"))
                    url = str(item.get("url", ""))
                    if not url:
                        continue
                    top.append(f"- {title}: {url}")
                if top:
                    return "Encontré estos resultados web:\n" + "\n".join(top)
            return "Ya hice la búsqueda web, pero no encontré resultados útiles en este intento."
        if interaction.plan.selected_tool == "tool_web_open" and interaction.data:
            title = str(interaction.data.get("title", "Página"))
            url = str(interaction.data.get("url", ""))
            excerpt = str(interaction.data.get("excerpt", "")).strip()
            snippet = excerpt[:360] + ("..." if len(excerpt) > 360 else "")
            return f"Leí {title} ({url}).\n\nResumen rápido: {snippet}" if snippet else f"Leí la página: {url}."
        if interaction.plan.selected_tool == "tool_web_follow_links" and interaction.data:
            pages = interaction.data.get("pages_visited", 0)
            visited = interaction.data.get("visited_pages", [])
            links = []
            if isinstance(visited, list):
                for page in visited[:3]:
                    if not isinstance(page, dict):
                        continue
                    title = str(page.get("title", "Página"))
                    url = str(page.get("url", ""))
                    if url:
                        links.append(f"- {title}: {url}")
            if links:
                return f"Recorrí {pages} páginas y prioricé estos hallazgos:\n" + "\n".join(links)
            return f"Recorrí {pages} páginas web para la investigación."
        if interaction.plan.selected_tool == "tool_explain_only":
            return (
                "Puedo ayudarte con consultas del sistema, archivos, git, logs, procesos, puertos, compresión, "
                "apertura de rutas, tareas de desarrollo y también investigación web. "
                "Prueba con preguntas como: qué desktop tengo, qué procesos consumen más RAM, "
                "muéstrame los puertos en escucha, busca en internet las últimas novedades de Textual, "
                "o lee esta URL y resúmela."
            )
        if interaction.summary:
            return interaction.summary
        return "Listo."
