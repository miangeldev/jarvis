from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import StrEnum
from pathlib import Path
from typing import Any


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExecutionMode(StrEnum):
    INFO = "info"
    SUGGEST_ONLY = "suggest_only"
    SAFE_EXEC = "safe_exec"
    DANGEROUS_EXEC = "dangerous_exec"


@dataclass(slots=True)
class ActionPlan:
    user_message: str
    intent: str
    risk_level: RiskLevel
    mode: ExecutionMode
    task_complete: bool
    explanation: str
    proposed_steps: list[str]
    command_preview: str | None
    needs_confirmation: bool
    selected_tool: str
    tool_args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, user_message: str, payload: dict[str, Any]) -> "ActionPlan":
        required = {
            "intent",
            "risk_level",
            "mode",
            "explanation",
            "proposed_steps",
            "needs_confirmation",
            "selected_tool",
            "tool_args",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(f"Missing plan fields: {', '.join(missing)}")

        return cls(
            user_message=user_message,
            intent=str(payload["intent"]),
            risk_level=RiskLevel(str(payload["risk_level"]).lower()),
            mode=ExecutionMode(str(payload["mode"]).lower()),
            task_complete=bool(payload.get("task_complete", True)),
            explanation=str(payload["explanation"]),
            proposed_steps=[str(step) for step in payload["proposed_steps"]],
            command_preview=(str(payload["command_preview"]) if payload.get("command_preview") else None),
            needs_confirmation=bool(payload["needs_confirmation"]),
            selected_tool=str(payload["selected_tool"]),
            tool_args=dict(payload["tool_args"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_message": self.user_message,
            "intent": self.intent,
            "risk_level": self.risk_level.value,
            "mode": self.mode.value,
            "task_complete": self.task_complete,
            "explanation": self.explanation,
            "proposed_steps": list(self.proposed_steps),
            "command_preview": self.command_preview,
            "needs_confirmation": self.needs_confirmation,
            "selected_tool": self.selected_tool,
            "tool_args": self.tool_args,
        }


@dataclass(slots=True)
class RuntimeOptions:
    cwd: Path
    assume_yes: bool = False
    suggest_only: bool = False
    sudo_password: str | None = field(default=None, repr=False)
    conversation_context: dict[str, Any] = field(default_factory=dict)
    follow_up_context: list[dict[str, Any]] = field(default_factory=list)
    session_id: str = field(default_factory=lambda: datetime.now(UTC).strftime("%Y%m%d%H%M%S"))


@dataclass(slots=True)
class PreparedAction:
    plan: ActionPlan
    effective_risk: RiskLevel
    needs_confirmation: bool
    warnings: list[str]
    blocked: bool
    command_preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "effective_risk": self.effective_risk.value,
            "needs_confirmation": self.needs_confirmation,
            "warnings": list(self.warnings),
            "blocked": self.blocked,
            "command_preview": self.command_preview,
        }


@dataclass(slots=True)
class InteractionResult:
    plan: ActionPlan
    effective_risk: RiskLevel
    needs_confirmation: bool
    warnings: list[str]
    executed: bool
    confirmed: bool
    blocked: bool
    summary: str
    policy_overridden: bool = False
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    command_preview: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    assistant_response: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)
    continuation_available: bool = False
    continuation_reason: str = ""
    continuation_command_preview: str | None = None
    continuation_step: int | None = None
    continuation_prepared: PreparedAction | None = field(default=None, repr=False)
    continuation_runtime: RuntimeOptions | None = field(default=None, repr=False)

    def to_follow_up_context(self) -> dict[str, Any]:
        return {
            "intent": self.plan.intent,
            "tool": self.plan.selected_tool,
            "summary": self.summary,
            "assistant_response": self.assistant_response,
            "returncode": self.returncode,
            "blocked": self.blocked,
            "warnings": list(self.warnings),
            "command_preview": self.command_preview,
            "stdout": self.stdout[:4000],
            "stderr": self.stderr[:4000],
            "data": self.data,
            "task_complete": self.plan.task_complete,
            "policy_overridden": self.policy_overridden,
            "continuation_available": self.continuation_available,
            "continuation_reason": self.continuation_reason,
        }
