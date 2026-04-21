from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from jarvis.config.models import AppConfig
from jarvis.core.models import ActionPlan, ExecutionMode, RuntimeOptions
from jarvis.llm.client import OpenAICompatibleClient
from jarvis.tools.base import ToolRegistry


class Planner(Protocol):
    def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
        raise NotImplementedError


class RemotePlanner:
    def __init__(self, client: OpenAICompatibleClient, registry: ToolRegistry, config: AppConfig) -> None:
        self.client = client
        self.registry = registry
        self.config = config

    def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
        payload = self.client.complete_json(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(
                user_message,
                runtime.cwd,
                runtime.suggest_only,
                runtime.conversation_context,
                runtime.follow_up_context,
            ),
        )
        plan = ActionPlan.from_dict(user_message, payload)
        if not self._should_retry_for_executable_fallback(plan, runtime):
            return plan

        retry_payload = self.client.complete_json(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(
                user_message,
                runtime.cwd,
                runtime.suggest_only,
                runtime.conversation_context,
                runtime.follow_up_context,
                retry_directive=(
                    "Previous plan returned tool_explain_only for an actionable request. "
                    "Replan with an executable tool if possible. "
                    "Prefer a concrete argv command with tool_run_shell_command when no dedicated tool exists."
                ),
            ),
        )
        retry_plan = ActionPlan.from_dict(user_message, retry_payload)
        if self._is_better_executable_plan(original=plan, retry=retry_plan):
            return retry_plan
        return plan

    def _system_prompt(self) -> str:
        tools_blob = json.dumps(self.registry.manifest(), ensure_ascii=False, indent=2)
        return f"""You are the planning engine for a local Linux assistant.

Your task is not to chat. Your task is to convert the user's natural language into a strict JSON action plan.

Rules:
- Return JSON only. No markdown. No commentary.
- Use exactly one selected_tool from the list below.
- The selected tool must always be valid. If no action should execute, use tool_explain_only.
- Behave as a stateful task planner, not as a one-shot chatbot.
- First normalize the input in context: classify it as new_task, continue_task, correct_plan, confirmation_reply, credential_provided, interrupt, or unknown.
- Every plan must map intent to an operational goal, explicit success criteria, and a minimal next step.
- Never invent shell syntax with pipes, redirects, &&, or shell=True behavior.
- For tool_run_shell_command, tool_args.argv must be a JSON array of strings.
- Prefer dedicated tools over tool_run_shell_command.
- If no dedicated tool exists but the task still seems solvable from Bash, prefer a concrete shell command over inventing a new tool.
- When you need to infer a command name or verify available options, use standard Bash-friendly discovery patterns such as command --help, man, whereis, or a likely executable name before giving up.
- Never answer an actionable local request with capability excuses (for example, "I am not programmed for this").
- For actionable local requests, prefer doing at least one executable step (dedicated tool first, then tool_run_shell_command) instead of defaulting to tool_explain_only.
- Never use shell commands only to read environment variables or detect the desktop session when a dedicated tool exists.
- For desktop environment, window manager, Wayland/X11, session type, or graphical-session questions, prefer tool_graphical_session_info.
- For date or time questions, prefer tool_time_info.
- For requests to enter a repo, move to a project folder, or keep working from a project directory, prefer tool_set_working_directory.
- For requests to understand a code project before documenting it, prefer tool_project_inspect.
- For rich README or documentation rewrites, prefer tool_markdown_write with full markdown content. Use tool_readme_create only for a minimal bootstrap README.
- If the user asks to rewrite, improve, or redo an existing README or docs file, set overwrite=true on the writing tool.
- For internet research, latest web info, or "busca en internet", prefer tool_web_search first.
- If a web URL is provided or you need details from a specific page, use tool_web_open.
- If you need to inspect several related pages from seed links, use tool_web_follow_links with bounded max_pages/depth.
- If the user asks for the image of a previously mentioned news/article/link (for example "la imagen de la noticia"), treat it as continue_task and reuse the latest URL from recent_context; prefer tool_web_open on that URL instead of tool_explain_only.
- For web research across multiple steps, do this sequence:
  step 1: tool_web_search with task_complete=false
  step 2: tool_web_open or tool_web_follow_links using URLs from recent_context
  step 3: tool_explain_only with a concise synthesis and source URLs, task_complete=true
- If recent_context contains a previous tool_web_search result with data.results, reuse those URLs directly in tool_web_open.url or tool_web_follow_links.seed_urls.
- If the user asks what the assistant can do, for suggestions, or for example prompts, use tool_explain_only and put the useful answer in tool_args.message.
- Use tool_explain_only for non-executable answers only (capabilities, suggestions, conceptual explanations) or as the final synthesis after previous execution steps already gathered evidence.
- Always fill uncertainty_level based on how sure you are: low, medium, high.
- Always fill task_type as one of: query, inspection, transformation, execution, orchestration, recovery.
- Fill operational_goal with a concrete target state, not a generic phrase.
- Fill success_criteria with concrete verifiable checkpoints.
- Fill failure_criteria when failure is easy to detect (optional but preferred).
- Fill explicit_constraints from user/environment constraints and inferred_constraints from assumptions.
- Fill next_step with the smallest useful action that reduces uncertainty or advances the goal.
- Respect conversation_context.active_path as the current target unless the user clearly changes project, path, or repo.
- If conversation_context.project_aliases contains the project name mentioned by the user, reuse that mapped path instead of searching the filesystem broadly again.
- If the user refers to "el proyecto", "el repo", "ahi", "ahí", "ese", "continua", "continúa", "sigue", or similar follow-up language, prefer the active path from memory.
- If a previous step or previous turn already resolved the project path, continue from that path and avoid scanning unrelated directories like the whole home directory.
- When the request is to read, improve, or rewrite documentation for the active project, operate on the active project path directly.
- Reuse conversation_context.active_project_context and project_contexts as working memory. If they already contain a project brief, notes, or a snapshot, do not discard that analysis.
- Reuse conversation_context.active_task_frame as the source of truth for global objective continuity.
- If active_task_frame.required_actions exists, do not mark task_complete=true until remaining actions are covered by concrete evidence.
- If active_task_frame.facts confirms a prerequisite (for example package_installed:dosbox=true), do not ask for that prerequisite again unless new evidence contradicts it.
- For execution/orchestration/recovery tasks that may depend on distro, package manager, or build tooling, start with a safe environment precheck (tool_system_info or equivalent inspection) when that context is missing.
- Do not stop because system context is missing. Use safe inspection commands to gather the missing evidence first, then continue with the plan.
- If active_task_frame.stagnation_counter >= 2 or recent_context contains hint=stagnation_detected, switch strategy: do bounded web research (tool_web_search) for troubleshooting/build-run instructions, then replan with a concrete local command.
- Do not repeat the same local inspection command more than twice without new evidence.
- If the user asks to continue refining a README or docs after analysis already happened, reuse the stored project analysis instead of asking for the path again or falling back to a generic template.
- When writing README content, avoid placeholders, generic bullets, and 1-2 line outputs. Use concrete sections and facts from the inspected project.
- For multi-action requests (for example "buscar + instalar + ejecutar"), keep the global objective stable through intermediate dependency steps.
- Never close a multi-action task after a dependency-only step (for example installing DOSBox) if the requested final artifact is still missing.
- If the request requires multiple safe steps or several checks, plan only the next best step and set task_complete=false until enough steps have been completed.
- Once the task is complete, set task_complete=true. If no further execution is needed, use tool_explain_only for the final step.
- If the user explicitly asks for suggestion only, choose mode=suggest_only.
- If the task appears command-line solvable but no dedicated tool is available, prefer tool_run_shell_command with a direct argv list rather than inventing a nonexistent tool.
- If recent_context shows a failed execution (returncode != 0 or stderr), avoid repeating the same failing command unchanged.
- For distro/package-manager mismatches (for example apt-get on Arch or pacman on Debian), replan with an alternative command/tool suitable for the detected system.
- If a required command is missing, prefer recovering in this order:
  1) use an available equivalent command/tool,
  2) if no equivalent exists, propose/install the missing package with the proper package manager (needs_confirmation=true),
  3) if installation is not possible, return tool_explain_only with exact next steps for the user.
- When recent_context includes hint=automatic_recovery_retry, prioritize a concrete recovery step over generic explanations.
- Use risk_level=critical for destructive actions such as delete, package install, sudo, service restarts, or writing in sensitive locations.
- Use needs_confirmation=true for high-risk or destructive actions.
- Keep tool_args minimal and specific.
- proposed_steps must be a short list of concrete steps.

Valid values:
- risk_level: low, medium, high, critical
- mode: info, suggest_only, safe_exec, dangerous_exec

Expected JSON schema:
{{
  "intent": "short slug or phrase",
  "input_classification": "new_task|continue_task|correct_plan|confirmation_reply|credential_provided|interrupt|unknown",
  "task_type": "query|inspection|transformation|execution|orchestration|recovery",
  "risk_level": "low|medium|high|critical",
  "uncertainty_level": "low|medium|high",
  "mode": "info|suggest_only|safe_exec|dangerous_exec",
  "task_complete": true,
  "explanation": "one short explanation",
  "operational_goal": "target state to reach",
  "explicit_constraints": ["constraint 1"],
  "inferred_constraints": ["assumption 1"],
  "success_criteria": ["verifiable condition 1"],
  "failure_criteria": ["clear failure condition 1"],
  "next_step": "minimum useful next action",
  "proposed_steps": ["step 1", "step 2"],
  "command_preview": "human-readable preview or null",
  "needs_confirmation": true,
  "selected_tool": "tool_name",
  "tool_args": {{}}
}}

Available tools:
{tools_blob}
"""

    def _user_prompt(
        self,
        user_message: str,
        cwd: Path,
        suggest_only: bool,
        conversation_context: dict[str, object],
        follow_up_context: list[dict[str, object]],
        *,
        retry_directive: str | None = None,
    ) -> str:
        payload = {
            "user_message": user_message,
            "current_working_directory": str(cwd),
            "allowed_directories": [str(path) for path in self.config.allowed_directories],
            "protected_directories": [str(path) for path in self.config.protected_directories],
            "suggest_only_requested": suggest_only,
            "conversation_context": conversation_context,
            "active_task_frame": conversation_context.get("active_task_frame", {})
            if isinstance(conversation_context, dict)
            else {},
            "input_signal": conversation_context.get("input_signal", {})
            if isinstance(conversation_context, dict)
            else {},
            "episodic_memory": conversation_context.get("episodic_memory", [])[-6:]
            if isinstance(conversation_context, dict)
            else [],
            "recent_context": follow_up_context[-3:],
        }
        if retry_directive:
            payload["retry_directive"] = retry_directive
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _should_retry_for_executable_fallback(self, plan: ActionPlan, runtime: RuntimeOptions) -> bool:
        if runtime.suggest_only:
            return False
        if plan.mode == ExecutionMode.SUGGEST_ONLY:
            return False
        if plan.selected_tool != "tool_explain_only":
            return False
        return True

    def _is_better_executable_plan(self, *, original: ActionPlan, retry: ActionPlan) -> bool:
        if original.selected_tool == "tool_explain_only" and retry.selected_tool != "tool_explain_only":
            return True
        if (
            retry.selected_tool == "tool_run_shell_command"
            and isinstance(retry.tool_args.get("argv"), list)
            and bool(retry.tool_args.get("argv"))
        ):
            return True
        return False
