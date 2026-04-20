from __future__ import annotations

from typing import TYPE_CHECKING

from jarvis.core.memory import SessionMemory
from jarvis.core.models import (
    ActionPlan,
    ExecutionMode,
    InteractionResult,
    PreparedAction,
    RiskLevel,
    RuntimeOptions,
)

if TYPE_CHECKING:
    from jarvis.core.orchestrator import Orchestrator

__all__ = [
    "ActionPlan",
    "ExecutionMode",
    "InteractionResult",
    "Orchestrator",
    "PreparedAction",
    "RiskLevel",
    "RuntimeOptions",
    "SessionMemory",
]


def __getattr__(name: str) -> object:
    if name == "Orchestrator":
        from jarvis.core.orchestrator import Orchestrator

        return Orchestrator
    raise AttributeError(name)
