from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from jarvis.core.models import InteractionResult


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


@dataclass(slots=True)
class SessionMemory:
    active_path: str | None = None
    active_project_name: str | None = None
    project_aliases: dict[str, str] = field(default_factory=dict)
    project_contexts: dict[str, dict[str, Any]] = field(default_factory=dict)
    recent_turns: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_context_dict(cls, payload: dict[str, Any] | None) -> "SessionMemory":
        if not isinstance(payload, dict):
            return cls()

        aliases = payload.get("project_aliases")
        contexts = payload.get("project_contexts")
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
            "recent_turns": list(self.recent_turns[-6:]),
        }

    def context_for_request(self, user_message: str, cwd: Path) -> dict[str, Any]:
        snapshot = SessionMemory.from_context_dict(self.to_context_dict())
        snapshot._remember_text(user_message, cwd)
        return snapshot.to_context_dict()

    def remember_turn(self, user_message: str, result: InteractionResult, cwd: Path) -> None:
        self._remember_text(user_message, cwd)
        path = self._best_path_candidate(user_message, result, cwd)
        if path is not None:
            project_names = _extract_project_names(user_message)
            self._set_active_path(path, project_names)
        if self.active_path:
            self._remember_project_context(Path(self.active_path), user_message, result)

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
        self.active_path = str(anchor)
        self.active_project_name = anchor.name or self.active_project_name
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
