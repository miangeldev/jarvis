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


class TaskType(StrEnum):
    QUERY = "query"
    INSPECTION = "inspection"
    TRANSFORMATION = "transformation"
    EXECUTION = "execution"
    ORCHESTRATION = "orchestration"
    RECOVERY = "recovery"


class InputClassification(StrEnum):
    NEW_TASK = "new_task"
    CONTINUE_TASK = "continue_task"
    CORRECT_PLAN = "correct_plan"
    CONFIRMATION_REPLY = "confirmation_reply"
    CREDENTIAL_PROVIDED = "credential_provided"
    INTERRUPT = "interrupt"
    UNKNOWN = "unknown"


class UncertaintyLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TaskResolutionStatus(StrEnum):
    RESOLVED = "resolved"
    PARTIALLY_RESOLVED = "partially_resolved"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELED = "canceled"
    PENDING_DECISION = "pending_decision"
    IN_PROGRESS = "in_progress"


class FailureType(StrEnum):
    NONE = "none"
    SYNTAX_OR_ARGS = "syntax_or_args"
    TOOL_MISSING = "tool_missing"
    PERMISSIONS = "permissions"
    RESOURCE_MISSING = "resource_missing"
    INCOMPATIBLE_STATE = "incompatible_state"
    TRANSIENT = "transient"
    LOGICAL = "logical"
    POST_VALIDATION = "post_validation"
    POLICY = "policy"
    UNKNOWN = "unknown"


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
    task_type: TaskType = TaskType.ORCHESTRATION
    input_classification: InputClassification = InputClassification.UNKNOWN
    uncertainty_level: UncertaintyLevel = UncertaintyLevel.MEDIUM
    operational_goal: str = ""
    explicit_constraints: list[str] = field(default_factory=list)
    inferred_constraints: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    failure_criteria: list[str] = field(default_factory=list)
    next_step: str = ""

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
            task_type=_parse_task_type(payload.get("task_type"), mode=str(payload["mode"]).lower()),
            input_classification=_parse_input_classification(payload.get("input_classification")),
            uncertainty_level=_parse_uncertainty_level(payload.get("uncertainty_level")),
            explanation=str(payload["explanation"]),
            operational_goal=str(payload.get("operational_goal", payload["explanation"])),
            proposed_steps=[str(step) for step in payload["proposed_steps"]],
            explicit_constraints=[str(item) for item in payload.get("explicit_constraints", []) if str(item).strip()],
            inferred_constraints=[str(item) for item in payload.get("inferred_constraints", []) if str(item).strip()],
            success_criteria=[str(item) for item in payload.get("success_criteria", []) if str(item).strip()],
            failure_criteria=[str(item) for item in payload.get("failure_criteria", []) if str(item).strip()],
            next_step=str(payload.get("next_step", "")),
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
            "task_type": self.task_type.value,
            "input_classification": self.input_classification.value,
            "uncertainty_level": self.uncertainty_level.value,
            "explanation": self.explanation,
            "operational_goal": self.operational_goal,
            "proposed_steps": list(self.proposed_steps),
            "explicit_constraints": list(self.explicit_constraints),
            "inferred_constraints": list(self.inferred_constraints),
            "success_criteria": list(self.success_criteria),
            "failure_criteria": list(self.failure_criteria),
            "next_step": self.next_step,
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
    validation_passed: bool | None = None
    validation_notes: list[str] = field(default_factory=list)
    failure_type: FailureType = FailureType.NONE
    task_status: TaskResolutionStatus = TaskResolutionStatus.IN_PROGRESS
    completion_reason: str = ""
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
            "validation_passed": self.validation_passed,
            "validation_notes": list(self.validation_notes),
            "failure_type": self.failure_type.value,
            "task_status": self.task_status.value,
            "completion_reason": self.completion_reason,
            "continuation_available": self.continuation_available,
            "continuation_reason": self.continuation_reason,
        }


def _parse_task_type(raw_value: object, *, mode: str) -> TaskType:
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            return TaskType(raw_value.lower())
        except ValueError:
            pass
    if mode == ExecutionMode.INFO.value:
        return TaskType.QUERY
    if mode == ExecutionMode.SUGGEST_ONLY.value:
        return TaskType.ORCHESTRATION
    return TaskType.EXECUTION


def _parse_input_classification(raw_value: object) -> InputClassification:
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            return InputClassification(raw_value.lower())
        except ValueError:
            return InputClassification.UNKNOWN
    return InputClassification.UNKNOWN


def _parse_uncertainty_level(raw_value: object) -> UncertaintyLevel:
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            return UncertaintyLevel(raw_value.lower())
        except ValueError:
            return UncertaintyLevel.MEDIUM
    return UncertaintyLevel.MEDIUM
