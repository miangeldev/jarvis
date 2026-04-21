from __future__ import annotations

import re
from dataclasses import replace
from time import monotonic
from typing import Callable
from urllib.parse import urlparse

from jarvis.core.history import HistoryLogger
from jarvis.core.memory import SessionMemory
from jarvis.core.models import (
    ActionPlan,
    ExecutionMode,
    FailureType,
    InteractionResult,
    PreparedAction,
    RiskLevel,
    RuntimeOptions,
    TaskResolutionStatus,
    TaskType,
)
from jarvis.llm.planner import Planner
from jarvis.llm.responder import Responder
from jarvis.security.policy import PolicyDecision, SecurityPolicy
from jarvis.tools.base import ToolRegistry, ToolRuntime

ConfirmationHandler = Callable[[ActionPlan, PolicyDecision, str | None], bool]
ProgressHandler = Callable[[dict[str, object]], None]
StopSignal = Callable[[], bool]
MAX_CHAIN_STEPS = 8
MAX_FAILURE_RECOVERY_STEPS = 3
DEFAULT_MAX_REPLANS_PER_TASK = 8
DEFAULT_MAX_ALTERNATIVE_STRATEGIES = 4
DEFAULT_MAX_PHASE_SECONDS = 240.0
DEFAULT_MAX_DESTRUCTIVE_STEPS_PER_CHAIN = 2
HARD_BARRIER_TOOLS = {"tool_file_delete", "tool_package_install"}
URL_RE = re.compile(r"https?://[^\s<>\"]+")
IMAGE_FOLLOW_UP_RE = re.compile(r"\b(imagen|foto|portada|thumbnail|captura|image)\b", re.IGNORECASE)
SYSTEM_FACT_KEYS = {"distribution", "system", "kernel", "machine", "python_version"}
SYSTEM_PRECHECK_INSPECTION_COMMANDS = {
    "ls",
    "pwd",
    "find",
    "rg",
    "grep",
    "cat",
    "sed",
    "awk",
    "head",
    "tail",
    "which",
    "whereis",
    "readlink",
    "realpath",
    "echo",
    "printf",
}
SYSTEM_PRECHECK_ENV_SENSITIVE_COMMANDS = {
    "sudo",
    "apt",
    "apt-get",
    "pacman",
    "dnf",
    "yum",
    "zypper",
    "pip",
    "pip3",
    "uv",
    "cmake",
    "make",
    "ninja",
    "meson",
    "cargo",
    "go",
    "npm",
    "pnpm",
    "yarn",
    "python",
    "python3",
}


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
        prepared = self._prepare_from_plan(plan, runtime)
        return self._maybe_promote_follow_up_image_plan(user_message, prepared, runtime)

    def _prepare_from_plan(self, plan: ActionPlan, runtime: RuntimeOptions) -> PreparedAction:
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

    def _maybe_promote_follow_up_image_plan(
        self,
        user_message: str,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
    ) -> PreparedAction:
        if prepared.plan.selected_tool != "tool_explain_only":
            return prepared
        if not IMAGE_FOLLOW_UP_RE.search(user_message):
            return prepared
        previous_url = self._extract_recent_web_url(runtime)
        if not previous_url:
            return prepared
        follow_up_plan = ActionPlan(
            user_message=user_message,
            intent="open-previous-news-for-image",
            risk_level=RiskLevel.MEDIUM,
            mode=ExecutionMode.SAFE_EXEC,
            task_complete=True,
            task_type=TaskType.INSPECTION,
            input_classification=prepared.plan.input_classification,
            uncertainty_level=prepared.plan.uncertainty_level,
            explanation="Abrir la noticia anterior para localizar su imagen de referencia.",
            operational_goal="Recuperar la imagen principal asociada a la noticia del turno previo.",
            success_criteria=["Se abre el artículo y se detecta al menos una imagen candidata."],
            failure_criteria=["No se detectan imágenes en la página objetivo."],
            next_step="Ejecutar tool_web_open con la URL reutilizada del contexto reciente.",
            proposed_steps=["Abrir el enlace reciente y extraer metadatos/imagenes"],
            command_preview=f"open webpage {previous_url}",
            needs_confirmation=False,
            selected_tool="tool_web_open",
            tool_args={"url": previous_url, "max_links": 20, "max_images": 12},
        )
        return self._prepare_from_plan(follow_up_plan, runtime)

    def _extract_recent_web_url(self, runtime: RuntimeOptions) -> str | None:
        for item in reversed(runtime.follow_up_context):
            if not isinstance(item, dict):
                continue
            data = item.get("data")
            candidate = self._extract_url_from_payload(data)
            if candidate:
                return candidate
            for key in ("assistant_response", "summary", "stdout", "command_preview", "url"):
                candidate = self._extract_url_from_payload(item.get(key))
                if candidate:
                    return candidate
        return None

    def _extract_url_from_payload(self, payload: object) -> str | None:
        if isinstance(payload, str):
            for match in URL_RE.finditer(payload):
                candidate = match.group(0).rstrip(").,;]}>\"'")
                parsed = urlparse(candidate)
                if parsed.scheme in {"http", "https"} and parsed.netloc:
                    return candidate
            return None
        if isinstance(payload, dict):
            for key in ("url",):
                value = payload.get(key)
                candidate = self._extract_url_from_payload(value)
                if candidate:
                    return candidate
            results = payload.get("results")
            if isinstance(results, list):
                for item in results:
                    candidate = self._extract_url_from_payload(item)
                    if candidate:
                        return candidate
            visited = payload.get("visited_pages")
            if isinstance(visited, list):
                for item in visited:
                    candidate = self._extract_url_from_payload(item)
                    if candidate:
                        return candidate
            links = payload.get("links")
            if isinstance(links, list):
                for item in links:
                    candidate = self._extract_url_from_payload(item)
                    if candidate:
                        return candidate
            for value in payload.values():
                candidate = self._extract_url_from_payload(value)
                if candidate:
                    return candidate
            return None
        if isinstance(payload, list):
            for item in payload:
                candidate = self._extract_url_from_payload(item)
                if candidate:
                    return candidate
        return None

    def can_auto_confirm(self, prepared: PreparedAction, runtime: RuntimeOptions) -> bool:
        return self._can_auto_confirm(prepared, runtime)

    def execute(
        self,
        prepared: PreparedAction,
        runtime: RuntimeOptions,
        confirmed: bool = True,
        progress: ProgressHandler | None = None,
        should_stop: StopSignal | None = None,
    ) -> InteractionResult:
        trace: list[dict[str, object]] = []
        current_runtime = runtime
        current_prepared = prepared
        current_confirmed = confirmed
        failure_recovery_attempts = 0
        alternative_strategy_attempts = 0
        replan_count = 0
        destructive_steps = 0
        started_at = monotonic()
        max_chain_steps = self._max_chain_steps()
        max_failure_recovery_steps = self._max_failure_recovery_steps()
        max_replans_per_task = self._max_replans_per_task()
        max_alternative_strategies = self._max_alternative_strategies()
        max_phase_seconds = self._max_phase_seconds()
        max_destructive_steps = self._max_destructive_steps_per_chain()
        last_interaction: InteractionResult | None = None
        stagnation_counter = 0
        previous_progress_signature: tuple[str, str, str, str] | None = None

        for iteration in range(max_chain_steps):
            step_number = iteration + 1
            if should_stop is not None and should_stop():
                canceled = self._build_stop_result(
                    interaction=last_interaction,
                    prepared=current_prepared,
                )
                canceled.trace = trace
                canceled.assistant_response = self._compose_response(canceled)
                self._log_interaction(canceled, runtime)
                return canceled
            elapsed = monotonic() - started_at
            if elapsed >= max_phase_seconds and last_interaction is not None:
                paused = self._pause_after_step(
                    interaction=replace(
                        last_interaction,
                        task_status=TaskResolutionStatus.PENDING_DECISION,
                        completion_reason="phase_time_budget_exhausted",
                    ),
                    trace=trace,
                    next_prepared=current_prepared,
                    next_runtime=current_runtime,
                    step_number=step_number,
                    reason=(
                        f"He pausado la tarea al alcanzar el presupuesto de tiempo ({max_phase_seconds:.0f}s). "
                        "Si confirmas, continúo desde el último punto estable."
                    ),
                )
                if progress is not None:
                    progress(
                        {
                            "stage": "awaiting_continue",
                            "step": step_number,
                            "intent": current_prepared.plan.intent,
                            "tool": current_prepared.plan.selected_tool,
                            "summary": paused.continuation_reason,
                            "trace_entry": self._continuation_trace_entry(current_prepared, step_number),
                        }
                    )
                self._log_interaction(paused, runtime)
                return paused
            if current_confirmed and self._requires_system_preflight(current_prepared, current_runtime):
                if progress is not None:
                    progress(
                        {
                            "stage": "step_start",
                            "step": step_number,
                            "intent": "system-preflight",
                            "tool": "tool_system_info",
                            "explanation": (
                                "Recolecto contexto del sistema antes de continuar con pasos de instalación/ejecución."
                            ),
                            "command_preview": "collect system information",
                        }
                    )

                preflight_plan = self._build_system_preflight_plan(current_prepared.plan.user_message)
                preflight_prepared = self._prepare_from_plan(preflight_plan, current_runtime)
                preflight_executed = self._execute_single(
                    preflight_prepared,
                    current_runtime,
                    confirmed=True,
                    allow_policy_override=False,
                )
                preflight = self._finalize_step(preflight_executed, runtime=current_runtime)
                preflight_data = dict(preflight.data)
                preflight_data["system_context_probe_attempted"] = True
                preflight_data["system_context_probe_succeeded"] = preflight.returncode == 0
                preflight = replace(preflight, data=preflight_data)
                last_interaction = preflight
                preflight_trace_entry = self._trace_entry(preflight, step_number)
                trace.append(preflight_trace_entry)
                if progress is not None:
                    progress(
                        {
                            "stage": "step_done",
                            "step": step_number,
                            "intent": preflight.plan.intent,
                            "tool": preflight.plan.selected_tool,
                            "summary": preflight.summary,
                            "returncode": preflight.returncode,
                            "task_complete": preflight.plan.task_complete,
                            "trace_entry": preflight_trace_entry,
                        }
                    )

                preflight_memory = SessionMemory.from_context_dict(current_runtime.conversation_context)
                preflight_memory.remember_turn(current_prepared.plan.user_message, preflight, current_runtime.cwd)
                preflight_follow_up = [
                    *current_runtime.follow_up_context,
                    preflight.to_follow_up_context(),
                    {
                        "hint": "system_preflight_completed",
                        "ok": preflight.returncode == 0,
                    },
                ]
                current_runtime = RuntimeOptions(
                    cwd=current_runtime.cwd,
                    assume_yes=current_runtime.assume_yes,
                    suggest_only=current_runtime.suggest_only,
                    conversation_context=preflight_memory.to_context_dict(),
                    follow_up_context=preflight_follow_up[-6:],
                    session_id=current_runtime.session_id,
                )
                if self._should_replan_after_system_preflight(current_prepared.plan):
                    current_prepared = self.prepare(current_prepared.plan.user_message, current_runtime)
                    current_confirmed = current_confirmed or self._can_auto_confirm(current_prepared, current_runtime)
                    if progress is not None:
                        progress(
                            {
                                "stage": "next_plan",
                                "step": step_number + 1,
                                "intent": current_prepared.plan.intent,
                                "tool": current_prepared.plan.selected_tool,
                                "needs_confirmation": current_prepared.needs_confirmation,
                                "command_preview": current_prepared.command_preview,
                            }
                        )
                continue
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
            executed_step = self._execute_single(
                current_prepared,
                current_runtime,
                current_confirmed,
                allow_policy_override=current_prepared.blocked and current_confirmed,
            )
            interaction = self._finalize_step(executed_step, runtime=current_runtime)
            last_interaction = interaction
            current_signature = (
                interaction.plan.selected_tool,
                (interaction.command_preview or "").strip(),
                interaction.task_status.value,
                interaction.completion_reason,
            )
            if previous_progress_signature == current_signature and interaction.task_status in {
                TaskResolutionStatus.IN_PROGRESS,
                TaskResolutionStatus.PENDING_DECISION,
                TaskResolutionStatus.PARTIALLY_RESOLVED,
            }:
                stagnation_counter += 1
            else:
                stagnation_counter = 0
            previous_progress_signature = current_signature
            if interaction.executed and interaction.effective_risk in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
                destructive_steps += 1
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
                max_failure_recovery_steps=max_failure_recovery_steps,
                alternative_strategy_attempts=alternative_strategy_attempts,
                max_alternative_strategies=max_alternative_strategies,
            )
            should_continue = continue_after_success or continue_after_failure
            if not should_continue:
                interaction.trace = trace
                interaction.assistant_response = self._compose_response(interaction)
                self._log_interaction(interaction, runtime)
                return interaction

            if replan_count >= max_replans_per_task:
                interaction = replace(
                    interaction,
                    task_status=TaskResolutionStatus.BLOCKED,
                    completion_reason="replan_budget_exhausted",
                    summary=(
                        f"{interaction.summary} Se agotó el presupuesto de replans "
                        f"({max_replans_per_task}) y detuve la recuperación para evitar bucles."
                    ),
                )
                interaction.trace = trace
                interaction.assistant_response = self._compose_response(interaction)
                self._log_interaction(interaction, runtime)
                return interaction

            if progress is not None:
                if continue_after_failure:
                    retry_number = failure_recovery_attempts + 1
                    summary = (
                        f"Paso {step_number} falló (exit {interaction.returncode}). "
                        f"Intentaré una alternativa automática ({retry_number}/{max_failure_recovery_steps})."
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
            if stagnation_counter >= 2:
                next_follow_up_context.append(
                    {
                        "hint": "stagnation_detected",
                        "stagnation_counter": stagnation_counter,
                        "recommendation": (
                            "If local execution keeps looping, perform bounded web research for troubleshooting "
                            "and replan with concrete alternatives."
                        ),
                    }
                )
            if continue_after_failure:
                failure_recovery_attempts += 1
                alternative_strategy_attempts += 1
                next_follow_up_context.append(
                    {
                        "hint": "automatic_recovery_retry",
                        "attempt": failure_recovery_attempts,
                        "max_attempts": max_failure_recovery_steps,
                        "last_returncode": interaction.returncode,
                        "last_summary": interaction.summary,
                        "last_failure_type": interaction.failure_type.value,
                    }
                )
            else:
                failure_recovery_attempts = 0
                alternative_strategy_attempts = 0
            replan_count += 1
            next_runtime = RuntimeOptions(
                cwd=current_runtime.cwd,
                assume_yes=current_runtime.assume_yes,
                suggest_only=current_runtime.suggest_only,
                conversation_context=next_memory.to_context_dict(),
                follow_up_context=next_follow_up_context[-6:],
                session_id=current_runtime.session_id,
            )
            next_prepared = self.prepare(interaction.plan.user_message, next_runtime)
            next_confirmed = self._can_auto_confirm(next_prepared, next_runtime)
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
            if (
                continue_after_success
                and destructive_steps >= max_destructive_steps
                and not self.policy.config.lab_mode
            ):
                paused = self._pause_after_step(
                    interaction=replace(
                        interaction,
                        task_status=TaskResolutionStatus.PENDING_DECISION,
                        completion_reason="destructive_budget_reached",
                    ),
                    trace=trace,
                    next_prepared=next_prepared,
                    next_runtime=next_runtime,
                    step_number=step_number + 1,
                    reason=(
                        f"He pausado la cadena porque ya ejecuté {destructive_steps} pasos de riesgo alto/crítico. "
                        "Si confirmas, continúo con el siguiente paso."
                    ),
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
            exhausted = self._finalize_step(exhausted, runtime=current_runtime)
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
                f"He pausado la cadena tras {max_chain_steps} pasos para no seguir indefinidamente. "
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

    def _build_stop_result(
        self,
        *,
        interaction: InteractionResult | None,
        prepared: PreparedAction,
    ) -> InteractionResult:
        if interaction is not None:
            return replace(
                interaction,
                continuation_available=False,
                continuation_reason="",
                continuation_command_preview=None,
                continuation_step=None,
                continuation_prepared=None,
                continuation_runtime=None,
                task_status=TaskResolutionStatus.CANCELED,
                completion_reason="stopped_by_user",
                summary="Ejecución detenida por el usuario.",
            )
        return InteractionResult(
            plan=prepared.plan,
            effective_risk=prepared.effective_risk,
            needs_confirmation=prepared.needs_confirmation,
            warnings=prepared.warnings,
            executed=False,
            confirmed=False,
            blocked=False,
            summary="Ejecución detenida por el usuario.",
            command_preview=prepared.command_preview,
            task_status=TaskResolutionStatus.CANCELED,
            completion_reason="stopped_by_user",
        )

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
        prepared_stub = PreparedAction(
            plan=plan,
            effective_risk=decision.effective_risk,
            needs_confirmation=decision.needs_confirmation,
            warnings=decision.warnings,
            blocked=decision.blocked,
            command_preview=preview,
        )
        if self._can_auto_confirm(prepared_stub, runtime):
            return True
        if decision.blocked:
            return self.confirm(plan, decision, preview)
        if not decision.needs_confirmation:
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
                "validation_passed": interaction.validation_passed,
                "validation_notes": interaction.validation_notes,
                "failure_type": interaction.failure_type.value,
                "task_status": interaction.task_status.value,
                "completion_reason": interaction.completion_reason,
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
            precondition_error = self._verify_preconditions(plan, tool, runtime)
            if precondition_error:
                summary = f"Precondition failed: {precondition_error}"
                stderr = precondition_error
                returncode = 2
                return InteractionResult(
                    plan=plan,
                    effective_risk=prepared.effective_risk,
                    needs_confirmation=prepared.needs_confirmation,
                    warnings=prepared.warnings,
                    executed=False,
                    confirmed=was_confirmed,
                    blocked=False,
                    summary=summary,
                    policy_overridden=policy_overridden,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=returncode,
                    command_preview=prepared.command_preview,
                    data=data,
                )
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
                    data = dict(result.data)
            except Exception as exc:  # noqa: BLE001
                summary = f"Execution failed: {exc}"
                stderr = str(exc)
                returncode = 1
        if not isinstance(data, dict):
            data = {}
        data.setdefault("runtime_lab_mode", bool(self.policy.config.lab_mode))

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
            "failure_type": interaction.failure_type.value,
            "validation_passed": interaction.validation_passed,
            "task_status": interaction.task_status.value,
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
            "failure_type": FailureType.NONE.value,
            "validation_passed": None,
            "task_status": TaskResolutionStatus.PENDING_DECISION.value,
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
            task_status=TaskResolutionStatus.PENDING_DECISION,
            completion_reason=interaction.completion_reason or "awaiting_user_decision",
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
        max_failure_recovery_steps: int,
        alternative_strategy_attempts: int,
        max_alternative_strategies: int,
    ) -> bool:
        if failure_recovery_attempts >= max_failure_recovery_steps:
            return False
        if alternative_strategy_attempts >= max_alternative_strategies:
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
        if interaction.failure_type in {FailureType.PERMISSIONS, FailureType.POLICY, FailureType.SYNTAX_OR_ARGS}:
            return False
        return True

    def _max_chain_steps(self) -> int:
        return max(1, int(getattr(self.policy.config, "max_chain_steps", MAX_CHAIN_STEPS)))

    def _max_failure_recovery_steps(self) -> int:
        return max(0, int(getattr(self.policy.config, "max_failure_recovery_steps", MAX_FAILURE_RECOVERY_STEPS)))

    def _max_replans_per_task(self) -> int:
        return max(1, int(getattr(self.policy.config, "max_replans_per_task", DEFAULT_MAX_REPLANS_PER_TASK)))

    def _max_alternative_strategies(self) -> int:
        return max(
            1,
            int(getattr(self.policy.config, "max_alternative_strategies", DEFAULT_MAX_ALTERNATIVE_STRATEGIES)),
        )

    def _max_phase_seconds(self) -> float:
        return max(30.0, float(getattr(self.policy.config, "max_phase_seconds", DEFAULT_MAX_PHASE_SECONDS)))

    def _max_destructive_steps_per_chain(self) -> int:
        return max(
            1,
            int(
                getattr(
                    self.policy.config,
                    "max_destructive_steps_per_chain",
                    DEFAULT_MAX_DESTRUCTIVE_STEPS_PER_CHAIN,
                )
            ),
        )

    def _verify_preconditions(self, plan: ActionPlan, tool, runtime: RuntimeOptions) -> str | None:  # type: ignore[no-untyped-def]
        if tool is None:
            return f"Tool not found: {plan.selected_tool}"
        if not runtime.cwd.exists():
            return f"Working directory does not exist: {runtime.cwd}"
        if not runtime.cwd.is_dir():
            return f"Working directory is not a directory: {runtime.cwd}"
        try:
            tool.preview(plan.tool_args, ToolRuntime(runtime.cwd, self.policy.config, sudo_password=runtime.sudo_password))
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        return None

    def _build_system_preflight_plan(self, user_message: str) -> ActionPlan:
        return ActionPlan(
            user_message=user_message,
            intent="collect-system-context",
            risk_level=RiskLevel.LOW,
            mode=ExecutionMode.INFO,
            task_complete=False,
            explanation="Recolectar datos base del sistema antes de pasos sensibles.",
            operational_goal="Tener distro, kernel y Python detectados para elegir comandos compatibles.",
            success_criteria=["Disponibles distribution, kernel y python_version."],
            failure_criteria=["No se pudo detectar el sistema local."],
            next_step="Ejecutar tool_system_info.",
            proposed_steps=["Detectar distribución, kernel y versión de Python"],
            command_preview="collect system information",
            needs_confirmation=False,
            selected_tool="tool_system_info",
            tool_args={},
            task_type=TaskType.INSPECTION,
        )

    def _requires_system_preflight(self, prepared: PreparedAction, runtime: RuntimeOptions) -> bool:
        plan = prepared.plan
        if runtime.suggest_only:
            return False
        if plan.mode in {ExecutionMode.INFO, ExecutionMode.SUGGEST_ONLY}:
            return False
        if plan.selected_tool in {
            "tool_explain_only",
            "tool_system_info",
            "tool_graphical_session_info",
            "tool_time_info",
            "tool_web_search",
            "tool_web_open",
            "tool_web_follow_links",
        }:
            return False
        if self._has_system_context(runtime):
            return False
        if plan.selected_tool == "tool_package_install":
            return True
        if plan.selected_tool == "tool_run_shell_command":
            argv = plan.tool_args.get("argv")
            if isinstance(argv, list) and argv:
                command = str(argv[0]).casefold()
                joined = " ".join(str(item).casefold() for item in argv)
                if command in SYSTEM_PRECHECK_ENV_SENSITIVE_COMMANDS:
                    return True
                if command in SYSTEM_PRECHECK_INSPECTION_COMMANDS and not any(
                    token in joined
                    for token in (
                        " install",
                        " build",
                        " compile",
                        " run",
                        " execute",
                        " launch",
                    )
                ):
                    return False
                if any(
                    token in joined
                    for token in (
                        " install",
                        " build",
                        " compile",
                        " run",
                        " execute",
                        " launch",
                        " cmake",
                        " ninja",
                        " make",
                    )
                ):
                    return True
        required_actions = self._required_actions_from_runtime(runtime)
        if {"install", "run"} & required_actions:
            return True
        return False

    def _should_replan_after_system_preflight(self, plan: ActionPlan) -> bool:
        return plan.selected_tool in {"tool_package_install", "tool_run_shell_command"}

    def _required_actions_from_runtime(self, runtime: RuntimeOptions) -> set[str]:
        task_frame = runtime.conversation_context.get("active_task_frame")
        if not isinstance(task_frame, dict):
            return set()
        raw_actions = task_frame.get("required_actions")
        if not isinstance(raw_actions, list):
            return set()
        return {str(item).strip().casefold() for item in raw_actions if str(item).strip()}

    def _has_system_context(self, runtime: RuntimeOptions) -> bool:
        context = runtime.conversation_context if isinstance(runtime.conversation_context, dict) else {}
        fact_sources: list[dict[str, object]] = []

        session_facts = context.get("session_facts")
        if isinstance(session_facts, dict):
            fact_sources.append(session_facts)
        task_frame = context.get("active_task_frame")
        if isinstance(task_frame, dict):
            facts = task_frame.get("facts")
            if isinstance(facts, dict):
                fact_sources.append(facts)

        merged: dict[str, object] = {}
        for source in fact_sources:
            merged.update(source)

        if bool(merged.get("system_context_probe_attempted")):
            return True
        return any(key in merged and merged.get(key) not in {None, ""} for key in SYSTEM_FACT_KEYS)

    def _finalize_step(self, interaction: InteractionResult, *, runtime: RuntimeOptions) -> InteractionResult:
        validation_passed, validation_notes = self._validate_step(interaction)
        failure_type = self._classify_failure_type(interaction, validation_passed)
        task_status, completion_reason = self._derive_task_status(
            interaction=interaction,
            validation_passed=validation_passed,
            failure_type=failure_type,
        )
        finalized = replace(
            interaction,
            validation_passed=validation_passed,
            validation_notes=validation_notes,
            failure_type=failure_type,
            task_status=task_status,
            completion_reason=completion_reason,
        )
        return self._apply_objective_completion_guard(finalized, runtime=runtime)

    def _validate_step(self, interaction: InteractionResult) -> tuple[bool | None, list[str]]:
        notes: list[str] = []
        if interaction.blocked:
            return False, ["Blocked by policy."]
        if interaction.needs_confirmation and not interaction.confirmed and not interaction.executed:
            return None, ["Pending user confirmation."]
        if not interaction.executed:
            if interaction.plan.selected_tool == "tool_explain_only":
                return True, ["No execution required for this step."]
            return None, ["No command executed in this step."]
        if interaction.returncode != 0:
            notes.append(f"Command exited with non-zero code ({interaction.returncode}).")
            return False, notes
        if interaction.plan.success_criteria:
            notes.append("Return code is zero; success criteria will be validated across chained steps.")
        return True, notes

    def _classify_failure_type(self, interaction: InteractionResult, validation_passed: bool | None) -> FailureType:
        if interaction.blocked:
            return FailureType.POLICY
        if validation_passed is False and interaction.returncode == 0:
            return FailureType.POST_VALIDATION
        if interaction.returncode == 0:
            return FailureType.NONE
        text = f"{interaction.summary}\n{interaction.stderr}".casefold()
        if "permission denied" in text or "sudo" in text and "password" in text:
            return FailureType.PERMISSIONS
        if "command not found" in text or "not found" in text and "tool" in text:
            return FailureType.TOOL_MISSING
        if "no such file" in text or "does not exist" in text or "not a directory" in text:
            return FailureType.RESOURCE_MISSING
        if "timeout" in text or "temporarily unavailable" in text or interaction.returncode in {124, 137, 408, 429, 503, 504}:
            return FailureType.TRANSIENT
        if "invalid" in text or "missing" in text and "argument" in text or "usage:" in text:
            return FailureType.SYNTAX_OR_ARGS
        if "blocked by security policy" in text:
            return FailureType.POLICY
        if "already exists" in text or "outside allowed directories" in text:
            return FailureType.INCOMPATIBLE_STATE
        return FailureType.LOGICAL

    def _derive_task_status(
        self,
        *,
        interaction: InteractionResult,
        validation_passed: bool | None,
        failure_type: FailureType,
    ) -> tuple[TaskResolutionStatus, str]:
        if interaction.blocked:
            return TaskResolutionStatus.BLOCKED, "blocked_by_policy"
        if interaction.needs_confirmation and not interaction.confirmed and not interaction.executed:
            if "canceled" in interaction.summary.casefold():
                return TaskResolutionStatus.CANCELED, "user_canceled_execution"
            return TaskResolutionStatus.PENDING_DECISION, "awaiting_confirmation"
        if interaction.returncode != 0:
            return TaskResolutionStatus.FAILED, f"execution_failed:{failure_type.value}"
        if interaction.plan.task_complete:
            if validation_passed is False:
                return TaskResolutionStatus.PARTIALLY_RESOLVED, "validation_incomplete"
            return TaskResolutionStatus.RESOLVED, "success_criteria_met"
        return TaskResolutionStatus.IN_PROGRESS, "step_completed_keep_working"

    def _apply_objective_completion_guard(
        self,
        interaction: InteractionResult,
        *,
        runtime: RuntimeOptions,
    ) -> InteractionResult:
        task_frame = runtime.conversation_context.get("active_task_frame", {})
        if not isinstance(task_frame, dict):
            return interaction
        required_actions = [
            str(item) for item in task_frame.get("required_actions", []) if isinstance(item, str) and item.strip()
        ]
        if not required_actions:
            return interaction

        completed_actions = [
            str(item) for item in task_frame.get("completed_actions", []) if isinstance(item, str) and item.strip()
        ]
        for action in self._infer_completed_actions_from_interaction(interaction):
            if action not in completed_actions:
                completed_actions.append(action)
        remaining_actions = [item for item in required_actions if item not in completed_actions]

        progress = {
            "required_actions": required_actions,
            "completed_actions": completed_actions,
            "remaining_actions": remaining_actions,
        }
        merged_data = dict(interaction.data)
        merged_data["objective_progress"] = progress

        if interaction.plan.task_complete and remaining_actions:
            guarded_plan = replace(interaction.plan, task_complete=False)
            notes = list(interaction.validation_notes)
            notes.append(
                "Global objective still pending; missing actions: "
                + ", ".join(remaining_actions)
                + "."
            )
            return replace(
                interaction,
                plan=guarded_plan,
                data=merged_data,
                validation_notes=notes[-8:],
                task_status=TaskResolutionStatus.IN_PROGRESS,
                completion_reason=f"objective_pending:{','.join(remaining_actions)}",
            )
        return replace(interaction, data=merged_data)

    def _infer_completed_actions_from_interaction(self, interaction: InteractionResult) -> list[str]:
        if interaction.returncode != 0:
            return []
        actions: list[str] = []
        tool = interaction.plan.selected_tool
        text = (
            f"{interaction.plan.intent}\n"
            f"{interaction.plan.explanation}\n"
            f"{interaction.plan.operational_goal}\n"
            f"{interaction.summary}"
        ).casefold()
        if tool in {"tool_web_search", "tool_web_open", "tool_web_follow_links"}:
            actions.append("search")
        if tool in {"tool_project_inspect", "tool_system_info", "tool_graphical_session_info"}:
            actions.append("inspect")
        if tool in {"tool_package_install"}:
            actions.append("install")
        if tool == "tool_run_shell_command":
            argv = interaction.plan.tool_args.get("argv")
            if isinstance(argv, list) and argv:
                command = str(argv[0]).casefold()
                inspection_commands = {
                    "find",
                    "rg",
                    "grep",
                    "ls",
                    "tree",
                    "cat",
                    "sed",
                    "awk",
                    "head",
                    "tail",
                    "pwd",
                    "which",
                    "whereis",
                    "locate",
                    "file",
                    "readlink",
                    "realpath",
                    "cmake",
                    "make",
                    "ninja",
                }
                if command in {"apt-get", "apt", "pacman", "dnf", "yum", "zypper", "pip", "pip3"} and any(
                    str(arg).casefold() in {"install", "-i", "--install"} or str(arg).startswith("-S")
                    for arg in argv[1:]
                ):
                    actions.append("install")
                elif command in inspection_commands:
                    actions.append("search")
                elif command.startswith("./") or command.startswith("/"):
                    actions.append("run")
                elif "run" in text and command not in {"echo", "printf"}:
                    actions.append("run")
        if any(token in text for token in {"busc", "search", "investig", "internet", "web"}):
            actions.append("search")
        if any(token in text for token in {"instal", "install", "dependenc"}):
            actions.append("install")
        if any(token in text for token in {"ejecut", "run", "launch", "arranc", "inicia", "probar"}):
            actions.append("run")
        ordered: list[str] = []
        for action in actions:
            if action not in ordered:
                ordered.append(action)
        return ordered

    def _can_auto_confirm(self, prepared: PreparedAction, runtime: RuntimeOptions) -> bool:
        if self.policy.config.lab_mode:
            if self._requires_hard_barrier_confirmation(prepared.plan):
                return False
            return True
        if not prepared.needs_confirmation:
            return True
        if runtime.assume_yes and prepared.effective_risk in {RiskLevel.LOW, RiskLevel.MEDIUM}:
            return True
        return False

    def _requires_hard_barrier_confirmation(self, plan: ActionPlan) -> bool:
        if not getattr(self.policy.config, "require_confirmation_for_hard_barriers_in_lab_mode", True):
            return False
        if plan.selected_tool in HARD_BARRIER_TOOLS:
            return True
        if plan.selected_tool != "tool_run_shell_command":
            return False
        argv = plan.tool_args.get("argv")
        if not isinstance(argv, list) or not argv:
            return False
        command = str(argv[0]).casefold()
        if command == "sudo":
            return True
        if command in {"rm", "mkfs", "dd", "shutdown", "reboot"}:
            return True
        if command in {"apt-get", "apt", "pacman", "dnf", "yum", "zypper"}:
            return True
        if command == "systemctl":
            return any(str(arg).casefold() in {"stop", "restart", "disable", "mask"} for arg in argv[1:])
        return False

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
        objective_progress = interaction.data.get("objective_progress") if isinstance(interaction.data, dict) else None
        if isinstance(objective_progress, dict):
            remaining = objective_progress.get("remaining_actions")
            if isinstance(remaining, list) and remaining:
                pending = ", ".join(str(item) for item in remaining)
                return (
                    f"Avancé la tarea, pero el objetivo global sigue pendiente. "
                    f"Acciones restantes: {pending}."
                )
        if interaction.task_status == TaskResolutionStatus.BLOCKED:
            attempted = f" Intentaba ejecutar: {interaction.command_preview}." if interaction.command_preview else ""
            return (
                "La tarea quedó bloqueada por política o por límites operativos."
                f"{attempted} Si quieres, la replanteo con un enfoque más seguro."
            )
        if interaction.task_status == TaskResolutionStatus.CANCELED:
            return "Cancelé la ejecución y mantuve el contexto listo para continuar cuando tú decidas."
        if interaction.task_status == TaskResolutionStatus.PARTIALLY_RESOLVED:
            return (
                "La tarea avanzó, pero no tengo evidencia suficiente para marcarla como totalmente resuelta. "
                "Puedo hacer una validación adicional en el siguiente paso."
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
            return (
                "La acción no terminó bien. "
                f"Clasificación del fallo: {interaction.failure_type.value}. "
                "Puedes abrir la salida técnica y sigo desde ahí."
            )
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
