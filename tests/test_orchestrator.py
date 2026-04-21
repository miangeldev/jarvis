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


def test_lab_mode_executes_blocked_action_without_prompt(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path], lab_mode=True)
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
            tool_args={"argv": ["sh", "-c", "printf lab-mode-ok"]},
        )
    )
    confirmations: list[tuple[bool, str | None]] = []
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda _plan, decision, preview: confirmations.append((decision.blocked, preview)) or False,
    )

    result = orchestrator.handle("ejecuta en lab mode", RuntimeOptions(cwd=tmp_path))

    assert confirmations == []
    assert result.executed is True
    assert result.confirmed is True
    assert result.policy_overridden is True
    assert result.returncode == 0
    assert "lab-mode-ok" in result.stdout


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


def test_lab_mode_keeps_hard_barrier_confirmation_for_sudo(tmp_path) -> None:
    config = AppConfig(
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path],
        lab_mode=True,
        require_confirmation_for_hard_barriers_in_lab_mode=True,
    )
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="sudo-update",
            risk_level="critical",
            mode="dangerous_exec",
            needs_confirmation=True,
            selected_tool="tool_run_shell_command",
            tool_args={"argv": ["sudo", "apt-get", "update"]},
        )
    )
    confirmations: list[bool] = []
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: confirmations.append(True) or False,
    )

    result = orchestrator.handle("actualiza paquetes con sudo", RuntimeOptions(cwd=tmp_path))

    assert confirmations == [True]
    assert result.executed is False
    assert result.task_status.value in {"canceled", "pending_decision"}


def test_orchestrator_sets_resolved_task_status_on_success(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="system-info",
            mode="info",
            selected_tool="tool_system_info",
            task_complete=True,
        )
    )
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("dime el sistema", RuntimeOptions(cwd=tmp_path))

    assert result.returncode == 0
    assert result.task_status.value == "resolved"


def test_orchestrator_respects_stop_signal(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=StaticPlanner(make_plan(selected_tool="tool_system_info", mode="info")),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )
    prepared = orchestrator.prepare("dime el sistema", RuntimeOptions(cwd=tmp_path))

    result = orchestrator.execute(
        prepared,
        RuntimeOptions(cwd=tmp_path),
        confirmed=True,
        should_stop=lambda: True,
    )

    assert result.task_status.value == "canceled"
    assert result.completion_reason == "stopped_by_user"


def test_lab_mode_skips_destructive_pause_for_non_barrier_steps(tmp_path) -> None:
    class FakeRiskyTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_risky",
            description="simulates a risky but allowed step",
            risk_level=RiskLevel.HIGH,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-risky"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="ok", returncode=0)

    class SequentialPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls == 1:
                return make_plan(
                    intent="risky-step-1",
                    risk_level="high",
                    mode="dangerous_exec",
                    selected_tool="tool_fake_risky",
                    needs_confirmation=True,
                    task_complete=False,
                )
            return make_plan(
                intent="risky-step-2",
                risk_level="high",
                mode="dangerous_exec",
                selected_tool="tool_fake_risky",
                needs_confirmation=True,
                task_complete=True,
            )

    config = AppConfig(
        history_dir=tmp_path / "history",
        allowed_directories=[tmp_path],
        lab_mode=True,
        max_destructive_steps_per_chain=1,
    )
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeRiskyTool())
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=SequentialPlanner(),
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("haz dos pasos riesgosos", RuntimeOptions(cwd=tmp_path))

    assert result.returncode == 0
    assert len(result.trace) == 2
    assert result.continuation_available is False


def test_orchestrator_does_not_close_task_when_required_actions_are_pending(tmp_path) -> None:
    class FakeInstallTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_install",
            description="simulates dependency installation",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-install"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="dependency installed", returncode=0)

    class FakeRunTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_run",
            description="simulates running the requested artifact",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-run"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="game executed", returncode=0)

    class SequentialPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls == 1:
                return make_plan(
                    intent="install-dependency",
                    selected_tool="tool_fake_install",
                    mode="safe_exec",
                    task_complete=True,
                    operational_goal="Instalar dependencia",
                )
            return make_plan(
                intent="run-artifact",
                selected_tool="tool_fake_run",
                mode="safe_exec",
                task_complete=True,
                operational_goal="Ejecutar juego",
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeInstallTool())
    registry.register(FakeRunTool())
    policy = SecurityPolicy(config, registry)
    planner = SequentialPlanner()
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle(
        "busca, instala y ejecuta",
        RuntimeOptions(
            cwd=tmp_path,
            conversation_context={
                "active_task_frame": {
                    "objective": "Buscar juego open source, instalarlo y ejecutarlo",
                    "required_actions": ["search", "install", "run"],
                    "completed_actions": ["search"],
                    "status": "in_progress",
                }
            },
        ),
    )

    assert planner.calls == 2
    assert len(result.trace) == 3
    assert result.trace[0]["tool"] == "tool_system_info"
    assert result.trace[1]["tool"] == "tool_fake_install"
    assert result.trace[2]["tool"] == "tool_fake_run"
    assert result.task_status.value == "resolved"


def test_orchestrator_emits_stagnation_hint_for_replanning(tmp_path) -> None:
    class FakeLoopTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_loop",
            description="repeats same successful step",
            risk_level=RiskLevel.LOW,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "loop-preview"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="same-output", returncode=0)

    class StagnationAwarePlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_stagnation_hint = False

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls >= 4:
                self.seen_stagnation_hint = any(
                    isinstance(item, dict) and item.get("hint") == "stagnation_detected"
                    for item in runtime.follow_up_context
                )
                return make_plan(
                    intent="close-after-stagnation",
                    selected_tool="tool_explain_only",
                    mode="suggest_only",
                    task_complete=True,
                )
            return make_plan(
                intent="looping-step",
                selected_tool="tool_fake_loop",
                mode="safe_exec",
                task_complete=False,
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeLoopTool())
    policy = SecurityPolicy(config, registry)
    planner = StagnationAwarePlanner()
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("avanza hasta resolver", RuntimeOptions(cwd=tmp_path))

    assert planner.calls >= 4
    assert planner.seen_stagnation_hint is True
    assert result.task_status.value in {"resolved", "in_progress"}


def test_orchestrator_promotes_image_follow_up_from_recent_news_url(tmp_path) -> None:
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = StaticPlanner(
        make_plan(
            intent="generic-answer",
            mode="suggest_only",
            selected_tool="tool_explain_only",
            tool_args={"message": "dime la URL exacta"},
            task_complete=True,
        )
    )
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    prepared = orchestrator.prepare(
        "la imagen de la noticia",
        RuntimeOptions(
            cwd=tmp_path,
            follow_up_context=[
                {
                    "assistant_response": (
                        "Noticia destacada en BBC: https://www.bbc.com/mundo/articles/cjexample1234"
                    ),
                    "summary": "respuesta previa",
                }
            ],
        ),
    )

    assert prepared.plan.selected_tool == "tool_web_open"
    assert prepared.plan.tool_args["url"] == "https://www.bbc.com/mundo/articles/cjexample1234"


def test_orchestrator_runs_system_preflight_before_sensitive_execution(tmp_path) -> None:
    class SensitivePlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_distribution_after_preflight = False

        def plan(self, user_message: str, runtime: RuntimeOptions) -> ActionPlan:
            self.calls += 1
            if self.calls >= 2:
                facts = runtime.conversation_context.get("active_task_frame", {}).get("facts", {})
                self.seen_distribution_after_preflight = isinstance(facts, dict) and bool(facts.get("distribution"))
            return make_plan(
                intent="build-and-run",
                mode="safe_exec",
                selected_tool="tool_run_shell_command",
                tool_args={"argv": ["python3", "--version"]},
                task_complete=True,
            )

    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    policy = SecurityPolicy(config, registry)
    planner = SensitivePlanner()
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle("compila y ejecuta el juego", RuntimeOptions(cwd=tmp_path))

    assert planner.calls >= 2
    assert planner.seen_distribution_after_preflight is True
    assert len(result.trace) >= 2
    assert result.trace[0]["tool"] == "tool_system_info"
    assert result.trace[1]["tool"] == "tool_run_shell_command"


def test_orchestrator_skips_system_preflight_when_system_facts_already_known(tmp_path) -> None:
    class FakeSensitiveTool(BaseTool):
        spec = ToolSpec(
            name="tool_fake_sensitive_known",
            description="sensitive step that should run without extra preflight",
            risk_level=RiskLevel.HIGH,
        )

        def preview(self, args: dict[str, object], runtime: ToolRuntime) -> str:
            return "fake-sensitive-known"

        def run(self, args: dict[str, object], runtime: ToolRuntime) -> ToolResult:
            return ToolResult(success=True, summary="ok", returncode=0)

    planner = StaticPlanner(
        make_plan(
            intent="install-and-run",
            risk_level="high",
            mode="safe_exec",
            selected_tool="tool_fake_sensitive_known",
            task_complete=True,
        )
    )
    config = AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path])
    history = HistoryLogger(config.history_dir)
    registry = build_registry()
    registry.register(FakeSensitiveTool())
    policy = SecurityPolicy(config, registry)
    orchestrator = Orchestrator(
        planner=planner,
        registry=registry,
        policy=policy,
        history=history,
        confirm=lambda *_: True,
    )

    result = orchestrator.handle(
        "continúa con instalación",
        RuntimeOptions(
            cwd=tmp_path,
            conversation_context={
                "session_facts": {"distribution": "Arch Linux", "system": "Linux"},
                "active_task_frame": {"facts": {"distribution": "Arch Linux"}},
            },
        ),
    )

    assert len(result.trace) == 1
    assert result.trace[0]["tool"] == "tool_fake_sensitive_known"
