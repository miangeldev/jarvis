import json
from pathlib import Path

from jarvis.config.models import AppConfig
from jarvis.core.models import RuntimeOptions
from jarvis.llm.planner import RemotePlanner
from jarvis.tools import build_registry


class SequencedClient:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = responses
        self.calls: list[dict[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        index = len(self.calls) - 1
        if index >= len(self._responses):
            raise AssertionError("Unexpected extra call to complete_json")
        return self._responses[index]


def _plan_payload(
    *,
    selected_tool: str,
    mode: str = "safe_exec",
    tool_args: dict[str, object] | None = None,
    task_complete: bool = True,
) -> dict[str, object]:
    return {
        "intent": "demo-intent",
        "risk_level": "low",
        "mode": mode,
        "task_complete": task_complete,
        "explanation": "demo",
        "proposed_steps": ["step"],
        "command_preview": None,
        "needs_confirmation": False,
        "selected_tool": selected_tool,
        "tool_args": tool_args or {},
    }


def test_planner_retries_when_first_plan_is_explain_only_for_executable_flow(tmp_path: Path) -> None:
    client = SequencedClient(
        [
            _plan_payload(
                selected_tool="tool_explain_only",
                mode="safe_exec",
                tool_args={"message": "No tengo función específica para eso."},
            ),
            _plan_payload(
                selected_tool="tool_run_shell_command",
                mode="safe_exec",
                tool_args={"argv": ["ls", "-la"]},
            ),
        ]
    )
    planner = RemotePlanner(client, build_registry(), AppConfig(allowed_directories=[tmp_path]))

    plan = planner.plan("lista los archivos del directorio actual", RuntimeOptions(cwd=tmp_path))

    assert plan.selected_tool == "tool_run_shell_command"
    assert len(client.calls) == 2
    first_payload = json.loads(client.calls[0]["user_prompt"])
    second_payload = json.loads(client.calls[1]["user_prompt"])
    assert "retry_directive" not in first_payload
    assert "retry_directive" in second_payload


def test_planner_does_not_retry_in_suggest_only_runtime(tmp_path: Path) -> None:
    client = SequencedClient(
        [
            _plan_payload(
                selected_tool="tool_explain_only",
                mode="suggest_only",
                tool_args={"message": "solo sugerencias"},
            )
        ]
    )
    planner = RemotePlanner(client, build_registry(), AppConfig(allowed_directories=[tmp_path]))

    plan = planner.plan("dame ideas", RuntimeOptions(cwd=tmp_path, suggest_only=True))

    assert plan.selected_tool == "tool_explain_only"
    assert len(client.calls) == 1


def test_planner_does_not_retry_when_plan_is_already_executable(tmp_path: Path) -> None:
    client = SequencedClient([_plan_payload(selected_tool="tool_system_info", mode="info")])
    planner = RemotePlanner(client, build_registry(), AppConfig(allowed_directories=[tmp_path]))

    plan = planner.plan("qué sistema tengo", RuntimeOptions(cwd=tmp_path))

    assert plan.selected_tool == "tool_system_info"
    assert len(client.calls) == 1


def test_planner_prompt_includes_active_task_frame_rules(tmp_path: Path) -> None:
    client = SequencedClient([_plan_payload(selected_tool="tool_explain_only", mode="suggest_only")])
    planner = RemotePlanner(client, build_registry(), AppConfig(allowed_directories=[tmp_path]))

    planner.plan(
        "continua",
        RuntimeOptions(
            cwd=tmp_path,
            suggest_only=True,
            conversation_context={
                "active_task_frame": {
                    "objective": "buscar, instalar y ejecutar",
                    "required_actions": ["search", "install", "run"],
                    "completed_actions": ["search"],
                }
            },
        ),
    )

    system_prompt = client.calls[0]["system_prompt"]
    user_payload = json.loads(client.calls[0]["user_prompt"])
    assert "active_task_frame.required_actions" in system_prompt
    assert "safe environment precheck" in system_prompt
    assert "la imagen de la noticia" in system_prompt
    assert user_payload["active_task_frame"]["required_actions"] == ["search", "install", "run"]
