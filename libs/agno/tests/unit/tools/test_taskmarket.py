"""Unit tests for TaskMarketTools."""

from unittest.mock import MagicMock, patch

import pytest

from agno.tools.taskmarket import TaskMarketTools


TASK_ID = "0x" + "a" * 64


def test_default_initialization_registers_only_read_tools():
    tools = TaskMarketTools()

    assert tools.name == "taskmarket_tools"
    assert set(tools.functions) == {"browse_tasks", "get_task", "track_task"}
    assert "create_task" not in tools.functions


def test_creation_tool_requires_constructor_opt_in():
    tools = TaskMarketTools(enable_create_task=True)

    assert "create_task" in tools.functions
    assert tools.functions["create_task"].requires_confirmation is True


def test_browse_tasks_builds_filtered_cli_command():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock(return_value={"ok": True, "data": {"tasks": []}})

    result = tools.browse_tasks(
        mode="bounty",
        tags="python, agents",
        reward_min_usdc=1,
        reward_max_usdc=5.5,
        deadline_hours=48,
        limit=10,
        cursor="next_page-1",
    )

    assert result["ok"] is True
    tools._run_cli.assert_called_once_with(
        [
            "task",
            "list",
            "--status",
            "open",
            "--limit",
            "10",
            "--mode",
            "bounty",
            "--tags",
            "python,agents",
            "--reward-min",
            "1",
            "--reward-max",
            "5.5",
            "--deadline-hours",
            "48",
            "--cursor",
            "next_page-1",
        ]
    )


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"limit": 0}, "limit"),
        ({"mode": "auction"}, "mode"),
        ({"tags": "safe,bad tag"}, "tags"),
        ({"reward_min_usdc": 5, "reward_max_usdc": 4}, "reward_max_usdc"),
    ],
)
def test_browse_tasks_rejects_invalid_filters(kwargs, error):
    tools = TaskMarketTools()
    tools._run_cli = MagicMock()

    result = tools.browse_tasks(**kwargs)

    assert result["ok"] is False
    assert error in result["error"]
    tools._run_cli.assert_not_called()


def test_get_task_validates_identifier_before_cli_call():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock()

    result = tools.get_task("not-a-task")

    assert result["ok"] is False
    tools._run_cli.assert_not_called()


def test_get_task_calls_official_cli():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock(return_value={"ok": True, "data": {"id": TASK_ID}})

    result = tools.get_task(TASK_ID)

    assert result["data"]["id"] == TASK_ID
    tools._run_cli.assert_called_once_with(["task", "get", TASK_ID])


def test_track_task_combines_details_and_visible_submissions():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock(
        side_effect=[
            {"ok": True, "data": {"id": TASK_ID, "status": "open"}},
            {"ok": True, "data": {"submissions": [{"id": "sub_1"}]}},
        ]
    )

    result = tools.track_task(TASK_ID)

    assert result == {
        "ok": True,
        "data": {
            "task": {"id": TASK_ID, "status": "open"},
            "submissions": {"submissions": [{"id": "sub_1"}]},
        },
        "submissions_error": None,
    }
    assert tools._run_cli.call_args_list[0].args[0] == ["task", "get", TASK_ID]
    assert tools._run_cli.call_args_list[1].args[0] == ["task", "submissions", TASK_ID]


def test_track_task_stops_if_task_is_not_available():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock(return_value={"ok": False, "error": "not found"})

    result = tools.track_task(TASK_ID)

    assert result == {"ok": False, "error": "not found"}
    tools._run_cli.assert_called_once()


@pytest.mark.asyncio
async def test_async_read_methods_use_same_behavior():
    tools = TaskMarketTools()
    tools._run_cli = MagicMock(
        side_effect=[
            {"ok": True, "data": {"tasks": []}},
            {"ok": True, "data": {"id": TASK_ID}},
            {"ok": True, "data": {"id": TASK_ID}},
            {"ok": True, "data": {"submissions": []}},
        ]
    )

    assert (await tools.abrowse_tasks())["ok"] is True
    assert (await tools.aget_task(TASK_ID))["data"]["id"] == TASK_ID
    assert (await tools.atrack_task(TASK_ID))["ok"] is True


def test_create_task_requires_explicit_confirmation():
    tools = TaskMarketTools(enable_create_task=True)
    tools._run_cli = MagicMock()

    result = tools.create_task(
        description="Investigate and document this reproducible problem.",
        reward_usdc=1,
        duration_hours=24,
        authorization_id="approval-001",
    )

    assert result["ok"] is False
    assert "confirmation" in result["error"]
    tools._run_cli.assert_not_called()


def test_create_task_enforces_limits_and_single_use_authorization():
    tools = TaskMarketTools(
        enable_create_task=True,
        max_reward_usdc=2,
        max_total_reward_usdc=3,
        max_tasks_per_session=2,
    )
    tools._run_cli = MagicMock(return_value={"ok": True, "data": {"id": TASK_ID}})
    description = "Investigate and document this reproducible problem."

    first = tools.create_task(description, 2, 24, "approval-001", confirmed=True)
    duplicate = tools.create_task(description, 1, 24, "approval-001", confirmed=True)
    over_session_limit = tools.create_task(description, 2, 24, "approval-002", confirmed=True)
    second = tools.create_task(description, 1, 24, "approval-002", confirmed=True)

    assert first["ok"] is True
    assert duplicate["ok"] is False
    assert "consumed" in duplicate["error"]
    assert over_session_limit["ok"] is False
    assert "remaining session limit" in over_session_limit["error"]
    assert second["ok"] is True
    assert second["session_limits"]["reserved_reward_usdc"] == "3"
    assert tools._run_cli.call_count == 2


def test_create_task_passes_arguments_without_shell():
    tools = TaskMarketTools(
        executable="taskmarket",
        enable_create_task=True,
        max_reward_usdc=1,
        max_total_reward_usdc=1,
        max_tasks_per_session=1,
    )
    completed = MagicMock(returncode=0, stdout='{"ok":true,"data":{"id":"task"}}', stderr="")

    with (
        patch("agno.tools.taskmarket.shutil.which", return_value="/usr/bin/taskmarket"),
        patch("agno.tools.taskmarket.subprocess.run", return_value=completed) as run,
    ):
        result = tools.create_task(
            description="Describe this task; the punctuation remains one argument.",
            reward_usdc=1,
            duration_hours=24,
            authorization_id="approval-001",
            confirmed=True,
        )

    assert result["ok"] is True
    assert run.call_args.kwargs["shell"] is False
    command = run.call_args.args[0]
    assert command[0] == "/usr/bin/taskmarket"
    assert command[command.index("--description") + 1] == "Describe this task; the punctuation remains one argument."
