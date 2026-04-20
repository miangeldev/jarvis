from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.core import SessionMemory
from jarvis.core.history import HistoryLogger
from jarvis.core.models import ActionPlan, RiskLevel, RuntimeOptions
from jarvis.core.orchestrator import MAX_CHAIN_STEPS, MAX_FAILURE_RECOVERY_STEPS, Orchestrator
from jarvis.security import SecurityPolicy
from jarvis.tools import build_registry
from jarvis.tools.base import BaseTool, ToolResult, ToolRuntime, ToolSpec


class StaticPlanner:
    def __init__(self, plan: ActionPlan) -> None:
        self._plan = plan

    def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
        return self._plan


def make_plan(**overrides) -> ActionPlan:
    payload = {
        "intent": "system-info",
        "risk_level": "low",
        "mode": "info",
        "task_complete": True,
        "explanation": "inspect system details",
        "proposed_steps": ["collect local info"],
        "command_preview": None,
        "needs_confirmation": False,
        "selected_tool": "tool_system_info",
        "tool_args": {},
    }
    payload.update(overrides)
    return ActionPlan.from_dict("mensaje", payload)


def test_info_plan_executes_without_confirmation(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(make_plan())
    confirmations: list[bool] = []
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: confirmations.append(True) or True,
    )

    result = orchestrator.handle("dime mi version de Python", RuntimeOptions(cwd=tmp_path))

    assert result.executed is True
    assert result.returncode == 0
    assert "python_version" in result.stdout
    assert confirmations == []


def test_dangerous_plan_is_not_executed_when_user_rejects(tmp_path) -> None:
    target = tmp_path / "targets"
    target.mkdir()
    (target / "a.tmp").write_text("demo", encoding="utf-8")

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="delete-files",
            risk_level="critical",
            mode="dangerous_exec",
            needs_confirmation=True,
            selected_tool="tool_file_delete",
            tool_args={"path": str(target), "pattern": "*.tmp", "recursive": False},
        )
    )
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: False,
    )

    result = orchestrator.handle("borra los .tmp", RuntimeOptions(cwd=tmp_path))

    assert result.executed is False
    assert result.confirmed is False
    assert result.summary == "Execution canceled by user."
    assert (target / "a.tmp").exists()


def test_explain_only_has_human_fallback_response(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="capabilities",
            mode="suggest_only",
            selected_tool="tool_explain_only",
            tool_args={},
        )
    )
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("que puedes hacer", RuntimeOptions(cwd=tmp_path))

    assert "Puedo ayudarte" in result.assistant_response


def test_orchestrator_can_chain_multiple_safe_steps(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    plans = [
        make_plan(
            intent="first-step",
            selected_tool="tool_system_info",
            task_complete=False,
        ),
        make_plan(
            intent="final-answer",
            mode="suggest_only",
            selected_tool="tool_explain_only",
            task_complete=True,
            tool_args={"message": "Resumen final"},
        ),
    ]

    class SequentialPlanner:
        def __init__(self, queued_plans: list[ActionPlan]) -> None:
            self.queued_plans = queued_plans

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            return self.queued_plans.pop(0)

    orchestrator = Orchestrator(
        planner=SequentialPlanner(plans),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("haz varias comprobaciones", RuntimeOptions(cwd=tmp_path))

    assert len(result.trace) == 2
    assert result.trace[0]["tool"] == "tool_system_info"
    assert result.plan.selected_tool == "tool_explain_only"


def test_orchestrator_propagates_project_memory_between_steps(tmp_path) -> None:
    project_dir = tmp_path / "dev" / "hardest_game"
    project_dir.mkdir(parents=True)
    (project_dir / "README.md").write_text("# hardest_game\n", encoding="utf-8")

    class FakeFindProjectTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_find_project",
            description="find a project and report its resolved path",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "resolve project path"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(
                success=True,
                summary=f"Proyecto encontrado en {project_dir}",
                stdout=str(project_dir),
            )

    class ContextAwarePlanner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls == 1:
                assert runtime.conversation_context["active_project_name"] == "hardest_game"
                return make_plan(
                    intent="find-project",
                    selected_tool="tool_fake_find_project",
                    mode="safe_exec",
                    task_complete=False,
                )

            assert runtime.conversation_context["active_path"] == str(project_dir)
            assert runtime.conversation_context["project_aliases"]["hardest_game"] == str(project_dir)
            return make_plan(
                intent="final-answer",
                mode="suggest_only",
                selected_tool="tool_explain_only",
                task_complete=True,
                tool_args={"message": "Proyecto localizado y listo para seguir."},
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeFindProjectTool())
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=ContextAwarePlanner(),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )
    memory = SessionMemory()

    result = orchestrator.handle(
        "por favor, encuentra el proyecto tú, se llama hardest_game",
        RuntimeOptions(
            cwd=tmp_path,
            conversation_context=memory.context_for_request(
                "por favor, encuentra el proyecto tú, se llama hardest_game",
                tmp_path,
            ),
        ),
    )

    assert len(result.trace) == 2
    assert result.trace[0]["tool"] == "tool_fake_find_project"
    assert result.plan.selected_tool == "tool_explain_only"


def test_orchestrator_pauses_with_continuation_after_chain_limit(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    plans = [
        make_plan(intent=f"step-{index}", selected_tool="tool_system_info", task_complete=False)
        for index in range(1, MAX_CHAIN_STEPS + 2)
    ]

    class SequentialPlanner:
        def __init__(self, queued_plans: list[ActionPlan]) -> None:
            self.queued_plans = queued_plans

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            return self.queued_plans.pop(0)

    orchestrator = Orchestrator(
        planner=SequentialPlanner(plans),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("sigue todos los pasos necesarios", RuntimeOptions(cwd=tmp_path))

    assert len(result.trace) == MAX_CHAIN_STEPS
    assert result.continuation_available is True
    assert result.continuation_prepared is not None
    assert result.continuation_runtime is not None
    assert result.continuation_step == MAX_CHAIN_STEPS + 1
    assert "continúo" in result.continuation_reason


def test_blocked_policy_action_can_execute_with_explicit_override(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="blocked-shell",
            risk_level="critical",
            mode="dangerous_exec",
            needs_confirmation=True,
            selected_tool="tool_run_shell_command",
            tool_args={"argv": ["sh", "-c", "printf override-ok"]},
        )
    )
    seen_confirmations: list[tuple[bool, str | None]] = []
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda _plan, decision, preview: seen_confirmations.append((decision.blocked, preview)) or True,
    )

    result = orchestrator.handle("ejecuta esto con override", RuntimeOptions(cwd=tmp_path))

    assert seen_confirmations
    assert seen_confirmations[0][0] is True
    assert result.executed is True
    assert result.confirmed is True
    assert result.policy_overridden is True
    assert result.returncode == 0
    assert "override-ok" in result.stdout
    assert result.to_follow_up_context()["policy_overridden"] is True


def test_blocked_policy_action_is_canceled_when_user_rejects_override(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="blocked-shell",
            risk_level="critical",
            mode="dangerous_exec",
            needs_confirmation=True,
            selected_tool="tool_run_shell_command",
            tool_args={"argv": ["sh", "-c", "printf should-not-run"]},
        )
    )
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: False,
    )

    result = orchestrator.handle("no confirmo override", RuntimeOptions(cwd=tmp_path))

    assert result.executed is False
    assert result.confirmed is False
    assert result.policy_overridden is False
    assert result.summary == "Execution canceled by user."
    assert result.returncode == 0


def test_orchestrator_retries_automatically_after_failed_step(tmp_path) -> None:
    class FakeFailTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_fail",
            description="always fail once",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-fail"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(
                success=False,
                summary="apt-get command not found",
                stderr="apt-get: command not found",
                returncode=127,
            )

    class FakeRecoverTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_recover",
            description="recover successfully",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-recover"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="recovered with an alternative path", returncode=0)

    class RecoveryAwarePlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_recovery_hint = False

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls == 2:
                self.seen_recovery_hint = any(
                    isinstance(item, dict) and item.get("hint") == "automatic_recovery_retry"
                    for item in runtime.follow_up_context
                )
            if self.calls == 1:
                return make_plan(
                    intent="first-failing-attempt",
                    selected_tool="tool_fake_fail",
                    mode="safe_exec",
                    task_complete=True,
                )
            return make_plan(
                intent="fallback-alternative",
                selected_tool="tool_fake_recover",
                mode="safe_exec",
                task_complete=True,
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeFailTool())
    registry.register(FakeRecoverTool())
    policy = SecurityPolicy(config, registry)
    planner = RecoveryAwarePlanner()
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("hazlo aunque falle y prueba alternativa", RuntimeOptions(cwd=tmp_path))

    assert planner.calls == 2
    assert planner.seen_recovery_hint is True
    assert len(result.trace) == 2
    assert result.trace[0]["tool"] == "tool_fake_fail"
    assert result.trace[0]["returncode"] == 127
    assert result.trace[1]["tool"] == "tool_fake_recover"
    assert result.returncode == 0
    assert result.plan.selected_tool == "tool_fake_recover"


def test_orchestrator_limits_failure_recovery_attempts(tmp_path) -> None:
    class FakeAlwaysFailTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_always_fail",
            description="always fail",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-always-fail"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=False, summary="still failing", stderr="still failing", returncode=1)

    class AlwaysFailPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            return make_plan(
                intent=f"failing-step-{self.calls}",
                selected_tool="tool_fake_always_fail",
                mode="safe_exec",
                task_complete=True,
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeAlwaysFailTool())
    policy = SecurityPolicy(config, registry)
    planner = AlwaysFailPlanner()
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("intenta resolver aunque falle", RuntimeOptions(cwd=tmp_path))

    assert len(result.trace) == MAX_FAILURE_RECOVERY_STEPS + 1
    assert result.returncode == 1
    assert planner.calls == MAX_FAILURE_RECOVERY_STEPS + 1
