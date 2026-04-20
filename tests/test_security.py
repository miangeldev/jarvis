from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.core.models import ActionPlan, ExecutionMode, RiskLevel, RuntimeOptions
from jarvis.security import SecurityPolicy
from jarvis.tools import build_registry


def make_plan(**overrides) -> ActionPlan:
    payload = {
        "intent": "test",
        "risk_level": "low",
        "mode": "safe_exec",
        "task_complete": True,
        "explanation": "test",
        "proposed_steps": ["one"],
        "command_preview": None,
        "needs_confirmation": False,
        "selected_tool": "tool_system_info",
        "tool_args": {},
    }
    payload.update(overrides)
    return ActionPlan.from_dict("mensaje", payload)


def test_shell_denylist_blocks_execution(tmp_path) -> None:
    config = AppConfig(
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path],
        command_denylist=["rm"],
    )
    policy = SecurityPolicy(config, build_registry())
    plan = make_plan(
        selected_tool="tool_run_shell_command",
        risk_level="critical",
        mode="dangerous_exec",
        needs_confirmation=True,
        tool_args={"argv": ["rm", "-rf", "demo"]},
    )

    decision = policy.evaluate(plan, RuntimeOptions(cwd=tmp_path))

    assert decision.blocked is True
    assert decision.effective_risk is RiskLevel.CRITICAL
    assert any("denylist" in warning for warning in decision.warnings)


def test_write_outside_allowed_directory_escalates_risk(tmp_path) -> None:
    config = AppConfig(
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path],
        protected_directories=[Path("/etc")],
    )
    policy = SecurityPolicy(config, build_registry())
    outside_path = tmp_path.parent / "outside-project"
    plan = make_plan(
        selected_tool="tool_readme_create",
        tool_args={"path": str(outside_path), "project_name": "demo"},
    )

    decision = policy.evaluate(plan, RuntimeOptions(cwd=tmp_path))

    assert decision.needs_confirmation is True
    assert decision.effective_risk in {RiskLevel.HIGH, RiskLevel.CRITICAL}
    assert any("outside allowed directories" in warning for warning in decision.warnings)


def test_python3_matches_python_allowlist(tmp_path) -> None:
    config = AppConfig(
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path],
        command_allowlist=["python"],
    )
    policy = SecurityPolicy(config, build_registry())
    plan = make_plan(
        selected_tool="tool_run_shell_command",
        tool_args={"argv": ["python3", "--version"]},
    )

    decision = policy.evaluate(plan, RuntimeOptions(cwd=tmp_path))

    assert not any("outside allowlist" in warning for warning in decision.warnings)
