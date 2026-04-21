from __future__ import annotations

from typing import TYPE_CHECKING

from jarvis.core.memory import SessionMemory
from jarvis.core.models import (
    ActionPlan,
    ExecutionMode,
    FailureType,
    InputClassification,
    InteractionResult,
    PreparedAction,
    RiskLevel,
    RuntimeOptions,
    TaskResolutionStatus,
    TaskType,
    UncertaintyLevel,
)

if TYPE_CHECKING:
    from jarvis.core.orchestrator import Orchestrator

__all__ = [
    "ActionPlan",
    "ExecutionMode",
    "FailureType",
    "InputClassification",
    "InteractionResult",
    "Orchestrator",
    "PreparedAction",
    "RiskLevel",
    "RuntimeOptions",
    "SessionMemory",
    "TaskResolutionStatus",
    "TaskType",
    "UncertaintyLevel",
]


def __getattr__(name: str) -> object:
    if name == "Orchestrator":
        from jarvis.core.orchestrator import Orchestrator

        return Orchestrator
    raise AttributeError(name)
