from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from jarvis.core.models import InputClassification, InteractionResult, TaskResolutionStatus


PROJECT_MARKERS = (
    ".git",
    "README",
    "README.md",
    "readme",
    "readme.md",
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "Makefile",
    "setup.py",
    "requirements.txt",
)
ABSOLUTE_PATH_RE = re.compile(r"(?P<path>~?/[^\s`\"'<>]+)")
RELATIVE_PATH_RE = re.compile(r"(?P<path>\b(?:[A-Za-z0-9._-]+/){1,}[A-Za-z0-9._-]+\b)")
PROJECT_NAME_RE = re.compile(
    r"(?:se\s+llama|llamad[oa])\s+`?([A-Za-z0-9._-]+)`?",
    re.IGNORECASE,
)
CONTINUE_RE = re.compile(
    r"\b(sigue|contin[uú]a|hazlo|continua|seguir|procede|dale|avanza)\b",
    re.IGNORECASE,
)
CORRECTION_RE = re.compile(
    r"\b(no\s+eso|mejor|corrige|ajusta|cambia|replantea|reformula)\b",
    re.IGNORECASE,
)
CONFIRMATION_RE = re.compile(r"\b(confirma|confirmar|\/confirm|ejecuta|adelante)\b", re.IGNORECASE)
CANCEL_RE = re.compile(r"\b(cancela|cancelar|\/cancel|det[eé]n|detener|stop)\b", re.IGNORECASE)
PASSWORD_RE = re.compile(r"\b(contrase[nñ]a|password|token|api[_\s-]?key|credencial)\b", re.IGNORECASE)
NEW_TASK_RE = re.compile(r"\b(nueva tarea|nuevo tema|otra cosa|cambiemos|desde cero)\b", re.IGNORECASE)
SEARCH_ACTION_RE = re.compile(r"\b(busc\w*|encuentr\w*|internet|web|investig\w*|google\w*)\b", re.IGNORECASE)
INSTALL_ACTION_RE = re.compile(r"\b(instal\w*|setup|configur\w*)\b", re.IGNORECASE)
RUN_ACTION_RE = re.compile(r"\b(ejecut\w*|prueb\w*|corr\w*|arranc\w*|inici\w*|lanz\w*)\b", re.IGNORECASE)
INSPECT_ACTION_RE = re.compile(r"\b(revisa|inspecciona|analiza|lee|verifica|checa)\b", re.IGNORECASE)
MANUAL_INSTALL_RE = re.compile(
    r"\b(?:ya\s+)?(?:instal[eé]|instale|instalado|tengo\s+instalado)\s+([a-zA-Z0-9._+-]+)\b",
    re.IGNORECASE,
)
MANUAL_HAVE_RE = re.compile(
    r"\b(?:ya\s+)?tengo\s+([a-zA-Z0-9._+-]+)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class SessionMemory:
    active_path: str | None = None
    active_project_name: str | None = None
    project_aliases: dict[str, str] = field(default_factory=dict)
    project_contexts: dict[str, dict[str, Any]] = field(default_factory=dict)
    session_facts: dict[str, Any] = field(default_factory=dict)
    active_task_frame: dict[str, Any] = field(default_factory=dict)
    episodic_memory: list[dict[str, Any]] = field(default_factory=list)
    recent_turns: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_context_dict(cls, payload: dict[str, Any] | None) -> "SessionMemory":
        if not isinstance(payload, dict):
            return cls()

        aliases = payload.get("project_aliases")
        contexts = payload.get("project_contexts")
        session_facts = payload.get("session_facts")
        active_task_frame = payload.get("active_task_frame")
        episodic_memory = payload.get("episodic_memory")
        turns = payload.get("recent_turns")
        return cls(
            active_path=_clean_optional_str(payload.get("active_path")),
            active_project_name=_clean_optional_str(payload.get("active_project_name")),
            project_aliases={
                _normalize_name(str(key)): str(value)
                for key, value in aliases.items()
                if _normalize_name(str(key)) and isinstance(value, str) and value.strip()
            }
            if isinstance(aliases, dict)
            else {},
            project_contexts={
                str(path): _sanitize_project_context(context)
                for path, context in contexts.items()
                if isinstance(contexts, dict) and isinstance(path, str) and path.strip() and isinstance(context, dict)
            }
            if isinstance(contexts, dict)
            else {},
            session_facts=_compact_data(session_facts) if isinstance(session_facts, dict) else {},
            active_task_frame=_sanitize_task_frame(active_task_frame) if isinstance(active_task_frame, dict) else {},
            episodic_memory=[
                _sanitize_episode(item) for item in episodic_memory if isinstance(item, dict)
            ][-24:]
            if isinstance(episodic_memory, list)
            else [],
            recent_turns=[turn for turn in turns if isinstance(turn, dict)][-6:] if isinstance(turns, list) else [],
        )

    def to_context_dict(self) -> dict[str, Any]:
        project_context_items = list(self.project_contexts.items())[-4:]
        if self.active_path and self.active_path in self.project_contexts and all(
            path != self.active_path for path, _ in project_context_items
        ):
            project_context_items = [*project_context_items[-3:], (self.active_path, self.project_contexts[self.active_path])]
        active_project_context = (
            _sanitize_project_context(self.project_contexts.get(self.active_path, {}))
            if self.active_path and self.active_path in self.project_contexts
            else {}
        )
        return {
            "active_path": self.active_path,
            "active_project_name": self.active_project_name,
            "project_aliases": dict(sorted(self.project_aliases.items())),
            "project_contexts": {
                path: _sanitize_project_context(context)
                for path, context in project_context_items
            },
            "active_project_context": active_project_context,
            "session_facts": _compact_data(self.session_facts),
            "active_task_frame": _sanitize_task_frame(self.active_task_frame),
            "episodic_memory": [_sanitize_episode(item) for item in self.episodic_memory[-24:]],
            "recent_turns": list(self.recent_turns[-6:]),
        }

    def context_for_request(self, user_message: str, cwd: Path) -> dict[str, Any]:
        snapshot = SessionMemory.from_context_dict(self.to_context_dict())
        input_classification = snapshot._classify_input(user_message)
        if input_classification == InputClassification.NEW_TASK:
            snapshot.active_task_frame = snapshot._bootstrap_task_frame(user_message, input_classification)
        elif input_classification == InputClassification.INTERRUPT:
            snapshot.active_task_frame = {}
        else:
            snapshot._refresh_task_frame_from_user_message(user_message, input_classification)
        snapshot._remember_text(user_message, cwd)
        context = snapshot.to_context_dict()
        context["input_signal"] = {
            "classification": input_classification.value,
            "raw_message": user_message[:1200],
        }
        return context

    def remember_turn(self, user_message: str, result: InteractionResult, cwd: Path) -> None:
        previous_path = self.active_path
        self._remember_text(user_message, cwd)
        path = self._best_path_candidate(user_message, result, cwd)
        if path is not None:
            project_names = _extract_project_names(user_message)
            self._set_active_path(path, project_names)
        if previous_path and self.active_path and previous_path != self.active_path:
            self.active_task_frame = {}
        if self.active_path:
            self._remember_project_context(Path(self.active_path), user_message, result)
        self._remember_task_frame(user_message, result)
        self._remember_episode(user_message, result)

        self.recent_turns.append(
            {
                "user_message": user_message,
                "intent": result.plan.intent,
                "tool": result.plan.selected_tool,
                "summary": result.summary,
                "assistant_response": result.assistant_response[:600],
                "returncode": result.returncode,
                "executed": result.executed,
                "blocked": result.blocked,
                "active_path": self.active_path,
                "active_project_name": self.active_project_name,
                "task_status": result.task_status.value,
                "failure_type": result.failure_type.value,
            }
        )
        self.recent_turns[:] = self.recent_turns[-6:]

    def _remember_text(self, text: str, cwd: Path) -> None:
        project_names = _extract_project_names(text)
        if project_names:
            self.active_project_name = project_names[-1]
            if self.active_path and _normalize_name(Path(self.active_path).name) not in {
                _normalize_name(name) for name in project_names
            }:
                self.active_path = None

        alias_path = self._best_alias_match(text)
        if alias_path is not None:
            self._set_active_path(alias_path, project_names)
            return

        candidate = self._choose_best_candidate(
            _extract_paths_from_text(text, cwd, self._candidate_bases(cwd)),
            project_names,
        )
        if candidate is not None:
            self._set_active_path(candidate, project_names)

    def _best_path_candidate(self, user_message: str, result: InteractionResult, cwd: Path) -> Path | None:
        project_names = _extract_project_names(user_message)
        string_sources = [
            user_message,
            result.summary,
            result.assistant_response,
            result.command_preview or "",
            result.stdout[:6000],
            result.stderr[:4000],
        ]
        for blob in _iter_string_values(result.plan.tool_args):
            string_sources.append(blob[:1200])
        for blob in _iter_string_values(result.data):
            string_sources.append(blob[:1200])
        for entry in result.trace:
            for blob in _iter_string_values(entry):
                string_sources.append(blob[:1200])

        candidates: list[Path] = []
        for source in string_sources:
            candidates.extend(_extract_paths_from_text(source, cwd, self._candidate_bases(cwd)))

        alias_path = self._best_alias_match(user_message)
        if alias_path is not None:
            candidates.append(alias_path)

        return self._choose_best_candidate(candidates, project_names)

    def _choose_best_candidate(self, candidates: Iterable[Path], project_names: Iterable[str]) -> Path | None:
        requested_names = {_normalize_name(name) for name in project_names if _normalize_name(name)}
        if self.active_project_name:
            normalized = _normalize_name(self.active_project_name)
            if normalized:
                requested_names.add(normalized)

        current_active = Path(self.active_path) if self.active_path else None
        ranked: dict[str, tuple[Path, tuple[int, int, int, int]]] = {}
        for candidate in candidates:
            anchor = _project_anchor(candidate)
            key = str(anchor)
            score = _score_candidate(anchor, requested_names, current_active)
            existing = ranked.get(key)
            if existing is None or score > existing[1]:
                ranked[key] = (anchor, score)

        if not ranked:
            return None
        return max(ranked.values(), key=lambda item: item[1])[0]

    def _best_alias_match(self, text: str) -> Path | None:
        lowered = text.casefold()
        for alias, raw_path in self.project_aliases.items():
            if not re.search(rf"(?<![a-z0-9_.-]){re.escape(alias)}(?![a-z0-9_.-])", lowered):
                continue
            path = Path(raw_path)
            if path.exists():
                return path
        return None

    def _candidate_bases(self, cwd: Path) -> list[Path]:
        bases = [cwd.resolve(), Path.home()]
        if self.active_path:
            active = Path(self.active_path)
            bases.insert(0, active if active.is_dir() else active.parent)
        seen: set[str] = set()
        unique: list[Path] = []
        for base in bases:
            key = str(base)
            if key in seen:
                continue
            seen.add(key)
            unique.append(base)
        return unique

    def _set_active_path(self, path: Path, project_names: Iterable[str]) -> None:
        anchor = _project_anchor(path)
        previous = self.active_path
        self.active_path = str(anchor)
        self.active_project_name = anchor.name or self.active_project_name
        if previous and previous != self.active_path:
            self.active_task_frame = {}
        if anchor.name:
            self.project_aliases[_normalize_name(anchor.name)] = str(anchor)
        for project_name in project_names:
            normalized = _normalize_name(project_name)
            if normalized:
                self.project_aliases[normalized] = str(anchor)

    def _remember_project_context(self, project_path: Path, user_message: str, result: InteractionResult) -> None:
        key = str(project_path)
        context = self.project_contexts.get(key, {"notes": []})
        context["path"] = key
        context["project_name"] = project_path.name
        context["last_intent"] = result.plan.intent
        context["last_tool"] = result.plan.selected_tool
        context["last_summary"] = result.summary[:600]
        context["last_user_message"] = user_message[:600]

        if result.data:
            context["last_data"] = _compact_data(result.data)
            if "project_brief" in result.data:
                context["project_brief"] = str(result.data["project_brief"])[:1200]
            if "analysis_summary" in result.data:
                context["analysis_summary"] = str(result.data["analysis_summary"])[:1600]
            snapshot_keys = {
                "languages",
                "frameworks",
                "entrypoints",
                "build_tools",
                "run_hints",
                "key_files",
                "asset_directories",
                "level_files",
                "top_level_entries",
                "requirements",
            }
            snapshot = {key: result.data[key] for key in snapshot_keys if key in result.data}
            if snapshot:
                context["snapshot"] = _compact_data(snapshot)

        notes = [str(note) for note in context.get("notes", []) if isinstance(note, str) and note.strip()]
        for candidate in _extract_memory_notes(result):
            if candidate not in notes:
                notes.append(candidate)
        context["notes"] = notes[-8:]
        if key in self.project_contexts:
            self.project_contexts.pop(key)
        self.project_contexts[key] = _sanitize_project_context(context)

    def _classify_input(self, text: str) -> InputClassification:
        stripped = text.strip()
        if not stripped:
            return InputClassification.UNKNOWN
        if CANCEL_RE.search(stripped):
            return InputClassification.INTERRUPT
        if CONFIRMATION_RE.search(stripped):
            return InputClassification.CONFIRMATION_REPLY
        if PASSWORD_RE.search(stripped):
            return InputClassification.CREDENTIAL_PROVIDED
        if CORRECTION_RE.search(stripped):
            return InputClassification.CORRECT_PLAN
        if CONTINUE_RE.search(stripped):
            return InputClassification.CONTINUE_TASK
        if NEW_TASK_RE.search(stripped):
            return InputClassification.NEW_TASK
        if self.active_task_frame:
            return InputClassification.CONTINUE_TASK
        return InputClassification.NEW_TASK

    def _bootstrap_task_frame(
        self,
        user_message: str,
        input_classification: InputClassification,
    ) -> dict[str, Any]:
        required_actions = _extract_required_actions(user_message)
        facts = _extract_manual_facts_from_user_message(user_message)
        if isinstance(self.session_facts, dict):
            for key, value in self.session_facts.items():
                facts[str(key)] = value
        frame = {
            "task_id": datetime.now(UTC).strftime("task-%Y%m%d%H%M%S"),
            "state": TaskResolutionStatus.IN_PROGRESS.value,
            "status": TaskResolutionStatus.IN_PROGRESS.value,
            "input_classification": input_classification.value,
            "task_type": "orchestration" if len(required_actions) > 1 else "execution",
            "goal": user_message[:1200],
            "objective": user_message[:1200],
            "required_actions": required_actions,
            "completed_actions": [],
            "open_subtasks": [],
            "completed_steps": [],
            "blockers": [],
            "facts": facts,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        return _sanitize_task_frame(frame)

    def _refresh_task_frame_from_user_message(
        self,
        user_message: str,
        input_classification: InputClassification,
    ) -> None:
        if not self.active_task_frame:
            return
        frame = _sanitize_task_frame(self.active_task_frame)
        frame["input_classification"] = input_classification.value
        if input_classification == InputClassification.CORRECT_PLAN:
            frame["goal"] = user_message[:1200]
            frame["objective"] = user_message[:1200]
            required_actions = _extract_required_actions(user_message)
            if required_actions:
                frame["required_actions"] = required_actions
                frame["completed_actions"] = []
        manual_facts = _extract_manual_facts_from_user_message(user_message)
        facts = frame.get("facts", {})
        if not isinstance(facts, dict):
            facts = {}
        for key, value in manual_facts.items():
            facts[key] = value
        if facts:
            frame["facts"] = facts
            if isinstance(self.session_facts, dict):
                for key, value in facts.items():
                    self.session_facts[str(key)] = value
        frame["last_user_message"] = user_message[:600]
        frame["updated_at"] = datetime.now(UTC).isoformat()
        self.active_task_frame = _sanitize_task_frame(frame)

    def _remember_task_frame(self, user_message: str, result: InteractionResult) -> None:
        existing = _sanitize_task_frame(self.active_task_frame)
        task_id = str(existing.get("task_id") or datetime.now(UTC).strftime("task-%Y%m%d%H%M%S"))
        previous_objective = str(existing.get("objective") or existing.get("goal") or "").strip()
        previous_last_tool = str(existing.get("last_tool") or "").strip()
        previous_last_summary = str(existing.get("last_summary") or "").strip()
        required_actions = [str(item) for item in existing.get("required_actions", []) if str(item).strip()]
        if not required_actions:
            required_actions = _extract_required_actions(previous_objective or user_message)
        completed_actions = [str(item) for item in existing.get("completed_actions", []) if str(item).strip()]
        inferred_completed_actions = _infer_completed_actions_from_result(result)
        for action in inferred_completed_actions:
            if action not in completed_actions:
                completed_actions.append(action)
        open_subtasks = [str(item) for item in existing.get("open_subtasks", []) if str(item).strip()]
        completed_steps = [str(item) for item in existing.get("completed_steps", []) if str(item).strip()]
        blockers = [str(item) for item in existing.get("blockers", []) if str(item).strip()]
        remaining_required_actions = [item for item in required_actions if item not in completed_actions]
        if result.plan.task_complete and not remaining_required_actions:
            open_subtasks = []
        else:
            for step in result.plan.proposed_steps[:3]:
                if step not in completed_steps and step not in open_subtasks:
                    open_subtasks.append(step)
        completed_steps.append(result.summary[:220] if result.summary else result.plan.intent)
        if result.blocked:
            blockers.append("blocked_by_policy")
        elif result.returncode != 0:
            blockers.append(result.failure_type.value)
        merged_facts: dict[str, Any] = {}
        if isinstance(self.session_facts, dict):
            merged_facts.update(_compact_data(self.session_facts))
        if isinstance(existing.get("facts"), dict):
            merged_facts.update(_compact_data(existing["facts"]))
        if result.data:
            merged_facts.update(_compact_data(result.data))
        for key, value in _extract_manual_facts_from_user_message(user_message).items():
            merged_facts[key] = value
        if isinstance(self.session_facts, dict):
            for key, value in merged_facts.items():
                self.session_facts[str(key)] = value
        objective = previous_objective or result.plan.operational_goal or result.plan.explanation
        stagnation_counter = int(existing.get("stagnation_counter", 0))
        if (
            previous_last_tool
            and previous_last_tool == result.plan.selected_tool
            and previous_last_summary
            and previous_last_summary == result.summary[:600]
            and result.task_status in {
                TaskResolutionStatus.IN_PROGRESS,
                TaskResolutionStatus.PENDING_DECISION,
                TaskResolutionStatus.PARTIALLY_RESOLVED,
            }
        ):
            stagnation_counter += 1
        else:
            stagnation_counter = 0
        frame = {
            "task_id": task_id,
            "state": result.task_status.value,
            "status": result.task_status.value,
            "input_classification": result.plan.input_classification.value,
            "task_type": result.plan.task_type.value,
            "goal": objective,
            "objective": objective,
            "success_criteria": list(result.plan.success_criteria),
            "failure_criteria": list(result.plan.failure_criteria),
            "explicit_constraints": list(result.plan.explicit_constraints),
            "inferred_constraints": list(result.plan.inferred_constraints),
            "facts": merged_facts,
            "required_actions": required_actions,
            "completed_actions": completed_actions,
            "remaining_actions": remaining_required_actions,
            "assumptions": [item for item in result.plan.inferred_constraints if item not in result.plan.explicit_constraints],
            "open_subtasks": open_subtasks[-10:],
            "completed_steps": completed_steps[-12:],
            "blockers": blockers[-6:],
            "last_intent": result.plan.intent,
            "last_tool": result.plan.selected_tool,
            "last_summary": result.summary[:600],
            "last_user_message": user_message[:600],
            "risk_level": result.effective_risk.value,
            "uncertainty_level": result.plan.uncertainty_level.value,
            "validation_passed": result.validation_passed,
            "validation_notes": list(result.validation_notes[-6:]),
            "failure_type": result.failure_type.value,
            "stagnation_counter": stagnation_counter,
            "recovery_attempts": int(existing.get("recovery_attempts", 0))
            + (1 if result.returncode != 0 and result.executed else 0),
            "replans": int(existing.get("replans", 0))
            + (1 if result.trace and len(result.trace) > 1 else 0),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self.active_task_frame = _sanitize_task_frame(frame)

    def _remember_episode(self, user_message: str, result: InteractionResult) -> None:
        if not result.executed and not result.summary:
            return
        episode = {
            "intent": result.plan.intent,
            "task_type": result.plan.task_type.value,
            "active_path": self.active_path,
            "tool": result.plan.selected_tool,
            "command_preview": result.command_preview,
            "summary": result.summary[:500],
            "status": result.task_status.value,
            "failure_type": result.failure_type.value,
            "user_message": user_message[:320],
            "created_at": datetime.now(UTC).isoformat(),
        }
        self.episodic_memory.append(_sanitize_episode(episode))
        self.episodic_memory[:] = self.episodic_memory[-24:]


def _iter_string_values(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            yield stripped
        return
    if isinstance(value, dict):
        for nested in value.values():
            yield from _iter_string_values(nested)
        return
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            yield from _iter_string_values(nested)
        return


def _sanitize_task_frame(frame: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in (
        "task_id",
        "state",
        "status",
        "input_classification",
        "task_type",
        "goal",
        "objective",
        "last_intent",
        "last_tool",
        "last_summary",
        "last_user_message",
        "risk_level",
        "uncertainty_level",
        "failure_type",
        "updated_at",
    ):
        if key in frame and frame[key] is not None and str(frame[key]).strip():
            sanitized[key] = _compact_data(frame[key])
    for key in (
        "success_criteria",
        "failure_criteria",
        "explicit_constraints",
        "inferred_constraints",
        "assumptions",
        "required_actions",
        "completed_actions",
        "remaining_actions",
        "open_subtasks",
        "completed_steps",
        "blockers",
        "validation_notes",
    ):
        if key in frame and isinstance(frame[key], list):
            sanitized[key] = [str(item)[:500] for item in frame[key] if str(item).strip()][:16]
    if "facts" in frame and isinstance(frame["facts"], dict):
        sanitized["facts"] = _compact_data(frame["facts"])
    if "validation_passed" in frame:
        sanitized["validation_passed"] = bool(frame["validation_passed"]) if frame["validation_passed"] is not None else None
    for key in ("recovery_attempts", "replans", "stagnation_counter"):
        if key in frame:
            try:
                sanitized[key] = max(0, int(frame[key]))
            except (TypeError, ValueError):
                continue
    return sanitized


def _sanitize_episode(episode: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in (
        "intent",
        "task_type",
        "active_path",
        "tool",
        "command_preview",
        "summary",
        "status",
        "failure_type",
        "user_message",
        "created_at",
    ):
        value = episode.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
            if text:
                sanitized[key] = text[:500]
            continue
        sanitized[key] = _compact_data(value)
    return sanitized


def _extract_required_actions(text: str) -> list[str]:
    lowered = text.casefold()
    actions: list[str] = []
    if SEARCH_ACTION_RE.search(lowered):
        actions.append("search")
    if INSPECT_ACTION_RE.search(lowered):
        actions.append("inspect")
    if INSTALL_ACTION_RE.search(lowered):
        actions.append("install")
    if RUN_ACTION_RE.search(lowered):
        actions.append("run")
    return actions


def _extract_manual_facts_from_user_message(text: str) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for match in MANUAL_INSTALL_RE.finditer(text):
        package = _normalize_name(match.group(1))
        if package:
            facts[f"package_installed:{package}"] = True
    for match in MANUAL_HAVE_RE.finditer(text):
        package = _normalize_name(match.group(1))
        if package:
            facts[f"user_has:{package}"] = True
    return facts


def _infer_completed_actions_from_result(result: InteractionResult) -> list[str]:
    actions: list[str] = []
    if result.returncode != 0:
        return actions

    text = (
        f"{result.plan.intent}\n"
        f"{result.plan.explanation}\n"
        f"{result.plan.operational_goal}\n"
        f"{result.summary}"
    ).casefold()

    web_tools = {"tool_web_search", "tool_web_open", "tool_web_follow_links"}
    if result.plan.selected_tool in web_tools:
        actions.append("search")
    if result.plan.selected_tool in {"tool_project_inspect", "tool_system_info", "tool_graphical_session_info"}:
        actions.append("inspect")
    if result.plan.selected_tool in {"tool_markdown_write", "tool_readme_create"}:
        actions.append("transform")
    if result.plan.selected_tool == "tool_package_install":
        actions.append("install")
    if result.plan.selected_tool == "tool_run_shell_command":
        argv = result.plan.tool_args.get("argv")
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
            install_commands = {"apt-get", "apt", "pacman", "dnf", "yum", "zypper", "pip", "pip3", "uv"}
            if command in install_commands and any(
                str(arg).casefold() in {"install", "-i", "--install"}
                or str(arg).startswith("-S")
                for arg in argv[1:]
            ):
                actions.append("install")
            elif command in inspection_commands:
                actions.append("search")
            elif command.startswith("./") or command.startswith("/"):
                actions.append("run")
            elif command in {"dosbox"} or "run" in result.plan.intent.casefold():
                actions.append("run")
    if any(token in text for token in {"busc", "search", "investig", "internet", "web"}):
        actions.append("search")
    if any(token in text for token in {"instal", "install", "dependenc"}):
        actions.append("install")
    if any(token in text for token in {"ejecut", "run", "launch", "arranc", "inicia", "probar"}):
        actions.append("run")

    # Deduplicate preserving order.
    ordered: list[str] = []
    for action in actions:
        if action not in ordered:
            ordered.append(action)
    return ordered


def _extract_paths_from_text(text: str, cwd: Path, bases: list[Path]) -> list[Path]:
    if not text:
        return []

    raw_candidates = [match.group("path") for match in ABSOLUTE_PATH_RE.finditer(text)]
    raw_candidates.extend(match.group("path") for match in RELATIVE_PATH_RE.finditer(text))

    paths: list[Path] = []
    seen: set[str] = set()
    for raw_candidate in raw_candidates:
        candidate = _resolve_candidate(raw_candidate, cwd, bases)
        if candidate is None:
            continue
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        paths.append(candidate)
    return paths


def _resolve_candidate(raw_candidate: str, cwd: Path, bases: list[Path]) -> Path | None:
    cleaned = raw_candidate.strip().strip("`'\".,;:!?()[]{}")
    if not cleaned or "://" in cleaned:
        return None

    path = Path(cleaned).expanduser()
    options: list[Path] = []
    if path.is_absolute() or cleaned.startswith("~"):
        options.append(path)
    else:
        parts = path.parts
        if parts and parts[0] == Path.home().name:
            options.append(Path("/home") / path)
        if parts and parts[0] == "home":
            options.append(Path("/") / path)
        options.extend(base / path for base in bases)
        options.append(cwd / path)

    seen: set[str] = set()
    for option in options:
        resolved = option.expanduser().resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if resolved.exists():
            return resolved
    return None


def _project_anchor(path: Path) -> Path:
    target = path.resolve(strict=False)
    if target.is_file() and target.name.casefold().startswith("readme"):
        return target.parent

    base = target if target.is_dir() else target.parent
    best = base
    for candidate in [base, *base.parents]:
        if candidate == candidate.parent:
            break
        if any((candidate / marker).exists() for marker in PROJECT_MARKERS):
            best = candidate
            if candidate.name not in {"src", "lib", "app", "tests", "docs"}:
                return candidate
    return best


def _score_candidate(path: Path, requested_names: set[str], current_active: Path | None) -> tuple[int, int, int, int]:
    score = 0
    if path.exists():
        score += 40
    if path.is_dir():
        score += 15
    if path.name.casefold() in requested_names:
        score += 60
    if current_active is not None and path == current_active:
        score += 25
    if current_active is not None and current_active in path.parents:
        score += 10
    if path.name.casefold() in {"home", "miguel", "dev", "projects", "code"}:
        score -= 20
    if path in {Path("/"), Path("/home"), Path.home()}:
        score -= 80
    return (
        score,
        len(path.parts),
        len(path.name),
        1 if path.is_dir() else 0,
    )


def _extract_project_names(text: str) -> list[str]:
    return [match.group(1) for match in PROJECT_NAME_RE.finditer(text) if match.group(1).strip()]


def _normalize_name(value: str) -> str:
    return value.strip().strip("`'\"").casefold()


def _clean_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_memory_notes(result: InteractionResult) -> list[str]:
    notes: list[str] = []
    if result.assistant_response and len(result.assistant_response.strip()) >= 80:
        notes.append(result.assistant_response.strip()[:1800])
    if result.summary and len(result.summary.strip()) >= 24:
        notes.append(result.summary.strip()[:600])
    if isinstance(result.data, dict):
        if result.data.get("analysis_summary"):
            notes.append(str(result.data["analysis_summary"]).strip()[:1800])
        elif result.data.get("project_brief"):
            notes.append(str(result.data["project_brief"]).strip()[:1400])
    return notes


def _compact_data(value: Any) -> Any:
    if isinstance(value, str):
        return value[:1600]
    if isinstance(value, dict):
        return {str(key): _compact_data(nested) for key, nested in list(value.items())[:20]}
    if isinstance(value, list):
        return [_compact_data(item) for item in value[:20]]
    return value


def _sanitize_project_context(context: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in (
        "path",
        "project_name",
        "project_brief",
        "analysis_summary",
        "last_intent",
        "last_tool",
        "last_summary",
        "last_user_message",
    ):
        if key in context and context[key]:
            sanitized[key] = _compact_data(context[key])
    if "notes" in context and isinstance(context["notes"], list):
        sanitized["notes"] = [str(note)[:1800] for note in context["notes"] if str(note).strip()][-8:]
    if "snapshot" in context and isinstance(context["snapshot"], dict):
        sanitized["snapshot"] = _compact_data(context["snapshot"])
    if "last_data" in context and isinstance(context["last_data"], dict):
        sanitized["last_data"] = _compact_data(context["last_data"])
    return sanitized
