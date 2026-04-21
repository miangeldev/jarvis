from pathlib import Path

from jarvis.core.memory import SessionMemory
from jarvis.core.models import ActionPlan, ExecutionMode, InteractionResult, RiskLevel, TaskResolutionStatus


def make_plan() -> ActionPlan:
    return ActionPlan(
        user_message="mensaje",
        intent="demo",
        risk_level=RiskLevel.LOW,
        mode=ExecutionMode.INFO,
        task_complete=True,
        explanation="demo",
        proposed_steps=["demo"],
        command_preview=None,
        needs_confirmation=False,
        selected_tool="tool_explain_only",
        tool_args={},
    )


def make_result(summary: str, assistant_response: str = "") -> InteractionResult:
    return InteractionResult(
        plan=make_plan(),
        effective_risk=RiskLevel.LOW,
        needs_confirmation=False,
        warnings=[],
        executed=False,
        confirmed=True,
        blocked=False,
        summary=summary,
        assistant_response=assistant_response,
    )


def test_session_memory_extracts_project_root_from_readme_path(tmp_path) -> None:
    project_dir = tmp_path / "dev" / "hardest_game"
    project_dir.mkdir(parents=True)
    readme_path = project_dir / "README.md"
    readme_path.write_text("# hardest_game\n", encoding="utf-8")

    memory = SessionMemory()
    result = make_result(
        summary=f"README creado en {readme_path}",
        assistant_response=f"Sí, ya te lo he dejado creado en:\n\n{readme_path}",
    )

    memory.remember_turn(
        "Podrías redactarme un readme algo más detallado en dev/hardest_game?",
        result,
        tmp_path,
    )

    assert memory.active_path == str(project_dir)
    assert memory.active_project_name == "hardest_game"
    assert memory.project_aliases["hardest_game"] == str(project_dir)


def test_session_memory_keeps_active_project_for_follow_up_turns(tmp_path) -> None:
    project_dir = tmp_path / "dev" / "hardest_game"
    project_dir.mkdir(parents=True)
    (project_dir / "README.md").write_text("# hardest_game\n", encoding="utf-8")

    memory = SessionMemory()
    memory.remember_turn(
        "por favor, encuentra el proyecto tú, se llama hardest_game",
        make_result(summary=f"Encontré el proyecto aquí: {project_dir}"),
        tmp_path,
    )

    context = memory.context_for_request("Lee el proyecto y redactame un readme un poco más detallado", tmp_path)

    assert context["active_path"] == str(project_dir)
    assert context["active_project_name"] == "hardest_game"


def test_session_memory_clears_previous_path_when_user_switches_project_name(tmp_path) -> None:
    first_project = tmp_path / "dev" / "foo_game"
    first_project.mkdir(parents=True)
    (first_project / "README.md").write_text("# foo_game\n", encoding="utf-8")

    memory = SessionMemory(active_path=str(first_project), active_project_name="foo_game")
    context = memory.context_for_request("encuentra el proyecto, se llama hardest_game", tmp_path)

    assert context["active_path"] is None
    assert context["active_project_name"] == "hardest_game"


def test_session_memory_keeps_project_analysis_notes(tmp_path) -> None:
    project_dir = tmp_path / "dev" / "hardest_game"
    project_dir.mkdir(parents=True)
    (project_dir / "README.md").write_text("# hardest_game\n", encoding="utf-8")

    result = make_result(
        summary="Análisis del proyecto completado",
        assistant_response=(
            "Ya revisé la estructura general del proyecto. Es un juego en Python con pygame, "
            "arquitectura por escenas, niveles JSON, editor de niveles y sistema de sonido."
        ),
    )
    result.data = {
        "path": str(project_dir),
        "project_brief": "Proyecto hardest_game en Python, usa pygame y tiene niveles JSON.",
        "analysis_summary": "Proyecto hardest_game en Python con pygame, editor de niveles y recursos de audio.",
        "languages": ["Python"],
        "frameworks": ["pygame"],
        "entrypoints": ["main.py", "level_editor.py"],
    }

    memory = SessionMemory(active_path=str(project_dir), active_project_name="hardest_game")
    memory.remember_turn("lee el proyecto para crear un README sólido", result, tmp_path)
    context = memory.context_for_request("rehaz el readme orientado a github", tmp_path)

    assert context["active_project_context"]["analysis_summary"].startswith("Proyecto hardest_game")
    assert "pygame" in context["active_project_context"]["project_brief"]
    assert any("arquitectura por escenas" in note for note in context["active_project_context"]["notes"])


def test_session_memory_context_exposes_input_signal_for_follow_up(tmp_path) -> None:
    memory = SessionMemory(active_task_frame={"task_id": "task-1", "status": "in_progress"})

    context = memory.context_for_request("sigue con el siguiente paso", tmp_path)

    assert context["input_signal"]["classification"] == "continue_task"


def test_session_memory_updates_active_task_frame_status(tmp_path) -> None:
    memory = SessionMemory()
    result = make_result(summary="README actualizado", assistant_response="Listo, README mejorado.")
    result.executed = True
    result.returncode = 0
    result.task_status = TaskResolutionStatus.RESOLVED
    result.validation_passed = True
    result.plan.success_criteria = ["README actualizado con secciones de instalación y uso"]

    memory.remember_turn("rehaz el readme de forma sólida", result, tmp_path)
    context = memory.to_context_dict()

    assert context["active_task_frame"]["status"] == "resolved"
    assert context["active_task_frame"]["last_intent"] == "demo"


def test_session_memory_bootstraps_required_actions_for_multi_step_request(tmp_path) -> None:
    memory = SessionMemory()

    context = memory.context_for_request(
        "Buscame un juego open source en internet, instalalo y ejecutalo para probarlo",
        tmp_path,
    )

    frame = context["active_task_frame"]
    assert frame["objective"].startswith("Buscame un juego")
    assert frame["required_actions"] == ["search", "install", "run"]
    assert frame["completed_actions"] == []


def test_session_memory_records_manual_install_claim_from_user_message(tmp_path) -> None:
    memory = SessionMemory(active_task_frame={"task_id": "task-1", "status": "in_progress"})

    context = memory.context_for_request("Instalé dosbox manualmente, puedes seguir", tmp_path)

    facts = context["active_task_frame"]["facts"]
    assert facts["package_installed:dosbox"] is True


def test_session_memory_preserves_global_objective_over_intermediate_step(tmp_path) -> None:
    memory = SessionMemory(
        active_task_frame={
            "task_id": "task-1",
            "status": "in_progress",
            "objective": "Buscar juego open source, instalarlo y ejecutarlo",
            "required_actions": ["search", "install", "run"],
            "completed_actions": ["search"],
        }
    )
    result = make_result(summary="dosbox instalado")
    result.executed = True
    result.returncode = 0
    result.task_status = TaskResolutionStatus.IN_PROGRESS
    result.plan.selected_tool = "tool_package_install"
    result.plan.operational_goal = "Instalar dosbox"

    memory.remember_turn("Reinténtalo", result, tmp_path)
    frame = memory.to_context_dict()["active_task_frame"]

    assert frame["objective"] == "Buscar juego open source, instalarlo y ejecutarlo"
    assert frame["completed_actions"] == ["search", "install"]
    assert frame["remaining_actions"] == ["run"]


def test_session_memory_keeps_session_facts_between_tasks(tmp_path) -> None:
    memory = SessionMemory()
    result = make_result(summary="ok")
    result.executed = True
    result.returncode = 0

    memory.remember_turn("Instalé dosbox manualmente, puedes seguir", result, tmp_path)
    context = memory.context_for_request("instálame doom I", tmp_path)

    facts = context["active_task_frame"]["facts"]
    assert facts["package_installed:dosbox"] is True
