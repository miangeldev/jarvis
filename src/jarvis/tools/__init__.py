from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jarvis.tools.base import ToolRegistry

__all__ = ["build_registry", "ToolRegistry"]


def build_registry() -> "ToolRegistry":
    from jarvis.tools.base import ToolRegistry
    from jarvis.tools.development import development_tools
    from jarvis.tools.files import file_tools
    from jarvis.tools.system import system_tools
    from jarvis.tools.web import web_tools

    registry = ToolRegistry()
    for tool in [*system_tools(), *file_tools(), *development_tools(), *web_tools()]:
        registry.register(tool)
    return registry


def __getattr__(name: str) -> object:
    if name == "ToolRegistry":
        from jarvis.tools.base import ToolRegistry

        return ToolRegistry
    raise AttributeError(name)
