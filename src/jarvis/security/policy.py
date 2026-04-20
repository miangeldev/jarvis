from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.config.models import AppConfig
from jarvis.core.models import ActionPlan, RiskLevel, RuntimeOptions
from jarvis.tools.base import ToolRegistry, resolve_path


RISK_ORDER = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


@dataclass(slots=True)
class PolicyDecision:
    effective_risk: RiskLevel
    needs_confirmation: bool
    blocked: bool
    warnings: list[str] = field(default_factory=list)


class SecurityPolicy:
    def __init__(self, config: AppConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def evaluate(self, plan: ActionPlan, runtime: RuntimeOptions) -> PolicyDecision:
        warnings: list[str] = []
        blocked = False
        tool = self.registry.get(plan.selected_tool)
        if tool is None:
            return PolicyDecision(
                effective_risk=RiskLevel.CRITICAL,
                needs_confirmation=False,
                blocked=True,
                warnings=[f"Unknown tool selected by planner: {plan.selected_tool}"],
            )

        effective_risk = self._max_risk(plan.risk_level, tool.spec.risk_level)
        needs_confirmation = bool(plan.needs_confirmation or tool.spec.always_confirm)

        path_warnings, path_risk = self._evaluate_paths(tool.spec.write_fields, plan.tool_args, runtime.cwd)
        warnings.extend(path_warnings)
        effective_risk = self._max_risk(effective_risk, path_risk)

        if plan.selected_tool == "tool_run_shell_command":
            shell_warnings, shell_risk, shell_blocked = self._evaluate_shell_command(plan.tool_args)
            warnings.extend(shell_warnings)
            effective_risk = self._max_risk(effective_risk, shell_risk)
            blocked = blocked or shell_blocked

        if effective_risk in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
            needs_confirmation = True
        if self.config.paranoia_mode:
            warnings.append("Paranoia mode is enabled.")
            needs_confirmation = True
        elif self.config.confirm_safe_actions and effective_risk in {RiskLevel.LOW, RiskLevel.MEDIUM}:
            needs_confirmation = True

        return PolicyDecision(
            effective_risk=effective_risk,
            needs_confirmation=needs_confirmation,
            blocked=blocked,
            warnings=warnings,
        )

    def _evaluate_paths(
        self,
        write_fields: tuple[str, ...],
        tool_args: dict[str, Any],
        cwd: Path,
    ) -> tuple[list[str], RiskLevel]:
        warnings: list[str] = []
        risk = RiskLevel.LOW
        for field in write_fields:
            for path in self._extract_paths(tool_args.get(field), cwd):
                if any(path == protected or path.is_relative_to(protected) for protected in self.config.protected_directories):
                    warnings.append(f"Write target touches protected path: {path}")
                    risk = self._max_risk(risk, RiskLevel.CRITICAL)
                elif not any(path == allowed or path.is_relative_to(allowed) for allowed in self.config.allowed_directories):
                    warnings.append(f"Write target is outside allowed directories: {path}")
                    risk = self._max_risk(risk, RiskLevel.HIGH)
        return warnings, risk

    def _extract_paths(self, raw_value: Any, cwd: Path) -> list[Path]:
        if raw_value is None:
            return []
        if isinstance(raw_value, str):
            return [resolve_path(raw_value, cwd)]
        if isinstance(raw_value, list):
            paths: list[Path] = []
            for item in raw_value:
                if isinstance(item, str):
                    paths.append(resolve_path(item, cwd))
            return paths
        return []

    def _evaluate_shell_command(self, tool_args: dict[str, Any]) -> tuple[list[str], RiskLevel, bool]:
        argv = tool_args.get("argv")
        if not isinstance(argv, list) or not argv:
            return ["Shell command received no argv payload."], RiskLevel.CRITICAL, True

        command = str(argv[0])
        warnings: list[str] = []
        risk = RiskLevel.MEDIUM
        blocked = False

        if command in {"bash", "sh", "zsh", "fish"} and any(str(arg).startswith("-c") for arg in argv[1:]):
            return ["Interactive shells with -c are blocked for safety."], RiskLevel.CRITICAL, True

        if command in self.config.command_denylist:
            warnings.append(f"Command prefix blocked by denylist: {command}")
            blocked = True
            risk = RiskLevel.CRITICAL

        if self.config.command_allowlist and not self._command_in_list(command, self.config.command_allowlist):
            warnings.append(f"Command prefix is outside allowlist: {command}")
            risk = self._max_risk(risk, RiskLevel.HIGH)

        if command == "sudo":
            warnings.append("Command uses sudo.")
            risk = self._max_risk(risk, RiskLevel.CRITICAL)

        if command in {"rm", "kill", "pkill"}:
            warnings.append(f"Destructive shell command detected: {command}")
            risk = self._max_risk(risk, RiskLevel.CRITICAL)

        if command == "pacman" and any(arg == "-R" or str(arg).startswith("-R") for arg in argv[1:]):
            warnings.append("Package removal requested through pacman.")
            risk = self._max_risk(risk, RiskLevel.CRITICAL)

        if command == "apt-get" and any(arg in {"remove", "purge", "autoremove"} for arg in argv[1:]):
            warnings.append("Package removal requested through apt-get.")
            risk = self._max_risk(risk, RiskLevel.CRITICAL)

        if command == "systemctl" and any(arg in {"stop", "restart", "disable"} for arg in argv[1:]):
            warnings.append("Potentially disruptive systemctl action detected.")
            risk = self._max_risk(risk, RiskLevel.CRITICAL)

        return warnings, risk, blocked

    def _max_risk(self, left: RiskLevel, right: RiskLevel) -> RiskLevel:
        return left if RISK_ORDER[left] >= RISK_ORDER[right] else right

    def _command_in_list(self, command: str, allowed: list[str]) -> bool:
        if command in allowed:
            return True
        if command.startswith("python") and "python" in allowed:
            return True
        if command.startswith("pip") and "pip" in allowed:
            return True
        return False
