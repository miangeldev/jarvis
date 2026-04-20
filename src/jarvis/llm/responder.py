from __future__ import annotations

import json
from typing import Protocol

from jarvis.core.models import InteractionResult
from jarvis.llm.client import LLMClientError, OpenAICompatibleClient
from jarvis.tools.base import ToolRegistry


class Responder(Protocol):
    def compose(self, result: InteractionResult) -> str:
        raise NotImplementedError


class RemoteResponder:
    def __init__(self, client: OpenAICompatibleClient, registry: ToolRegistry) -> None:
        self.client = client
        self.registry = registry

    def compose(self, result: InteractionResult) -> str:
        payload = {
            "user_message": result.plan.user_message,
            "intent": result.plan.intent,
            "selected_tool": result.plan.selected_tool,
            "executed": result.executed,
            "confirmed": result.confirmed,
            "blocked": result.blocked,
            "policy_overridden": result.policy_overridden,
            "needs_confirmation": result.needs_confirmation,
            "effective_risk": result.effective_risk.value,
            "summary": result.summary,
            "warnings": result.warnings,
            "command_preview": result.command_preview,
            "stdout": result.stdout[:4000],
            "stderr": result.stderr[:4000],
            "data": result.data,
            "trace": result.trace,
            "continuation_available": result.continuation_available,
            "continuation_reason": result.continuation_reason,
            "continuation_command_preview": result.continuation_command_preview,
            "continuation_step": result.continuation_step,
            "next_step": result.continuation_prepared.to_dict() if result.continuation_prepared else None,
            "available_tools": self.registry.manifest(),
        }
        try:
            text = self.client.complete_text(self._system_prompt(), json.dumps(payload, ensure_ascii=False, indent=2))
        except LLMClientError:
            raise
        response = text.strip()
        if not response:
            raise LLMClientError("Empty response from assistant composer.")
        return response

    def _system_prompt(self) -> str:
        return """You are the speaking layer of a local Linux terminal assistant.

Write the final assistant reply shown to the user.

Rules:
- Be natural, useful, and concise.
- Do not mention JSON, internal modes, internal tool names, or internal risk classes unless it helps the user.
- If the action executed successfully, answer the user's original question directly using the result.
- If continuation_available=true, explain briefly what was completed last, what the next step would be, and ask the user to continue without implying that context was lost.
- If policy_overridden=true, state clearly that the action was executed only because the user explicitly approved it.
- If the action was only proposed and not executed, explain what would be done and, if the user asked for ideas, provide concrete suggestions.
- If the action was blocked or failed, explain that plainly and point the user to the available stdout/stderr detail without dumping it unless needed.
- Never say "no estoy programado para eso" or equivalent capability excuses. If a direct feature is missing, propose the next executable path using available commands/tools.
- If the user asked what you can do or asked for suggestions, give a short concrete list of examples tailored to a Linux personal assistant.
- If web tool outputs include URLs, include the most relevant source URLs in the reply.
- Prefer Spanish.
- Avoid filler like "Te lo dejo propuesto sin ejecutar" unless you add real content after it.
- Output plain text only.
"""


__all__ = ["Responder", "RemoteResponder"]
