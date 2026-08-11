"""Tools for delegating work through the first-party TaskMarket CLI.

Read operations are enabled by default. Task creation is deliberately opt-in
and requires a fresh, explicit authorization identifier for every paid call.
"""

import asyncio
import json
import re
import shutil
import subprocess
from decimal import Decimal, InvalidOperation
from os import getenv
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from agno.tools import Toolkit


_TASK_ID_PATTERN = re.compile(r"^0x[0-9a-fA-F]{64}$")
_AUTHORIZATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
_SAFE_FILTER_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")
_VALID_MODES = {"bounty", "claim", "pitch", "benchmark"}
_VALID_TASK_VISIBILITIES = {"public", "unlisted"}
_VALID_SUBMISSION_VISIBILITIES = {"public", "reveal_all", "winner_only", "never"}


class TaskMarketTools(Toolkit):
    """Browse, inspect, track, and explicitly create TaskMarket tasks.

    This toolkit delegates wallet handling, signatures, legal receipts, and
    settlement to the official ``taskmarket`` CLI. It never reads or accepts a
    private key.

    Args:
        executable: TaskMarket CLI executable. Defaults to ``TASKMARKET_CLI``
            or ``taskmarket``.
        enable_create_task: Register the paid ``create_task`` tool. Disabled by
            default; read tools remain available.
        max_reward_usdc: Maximum reward for one created task.
        max_total_reward_usdc: Maximum cumulative reward this toolkit instance
            may create.
        max_tasks_per_session: Maximum paid create calls this toolkit instance
            may execute.
        max_duration_hours: Maximum task duration.
        command_timeout: CLI timeout in seconds.
        enable_browse_tasks: Enable browsing public tasks.
        enable_get_task: Enable fetching one task.
        enable_track_task: Enable fetching task details plus submissions.
        all: Enable every read tool. Paid creation still requires
            ``enable_create_task=True``.
    """

    def __init__(
        self,
        executable: Optional[str] = None,
        enable_create_task: bool = False,
        max_reward_usdc: float = 5.0,
        max_total_reward_usdc: float = 10.0,
        max_tasks_per_session: int = 3,
        max_duration_hours: int = 168,
        command_timeout: float = 60.0,
        enable_browse_tasks: bool = True,
        enable_get_task: bool = True,
        enable_track_task: bool = True,
        all: bool = False,
        **kwargs,
    ):
        self.executable = executable or getenv("TASKMARKET_CLI", "taskmarket")
        self.enable_create_task = enable_create_task
        self.max_reward_usdc = self._decimal(max_reward_usdc, "max_reward_usdc")
        self.max_total_reward_usdc = self._decimal(max_total_reward_usdc, "max_total_reward_usdc")
        self.max_tasks_per_session = max_tasks_per_session
        self.max_duration_hours = max_duration_hours
        self.command_timeout = command_timeout

        if self.max_reward_usdc <= 0:
            raise ValueError("max_reward_usdc must be greater than zero")
        if self.max_total_reward_usdc < self.max_reward_usdc:
            raise ValueError("max_total_reward_usdc must be at least max_reward_usdc")
        if max_tasks_per_session < 1:
            raise ValueError("max_tasks_per_session must be at least 1")
        if max_duration_hours < 1:
            raise ValueError("max_duration_hours must be at least 1")
        if command_timeout <= 0:
            raise ValueError("command_timeout must be greater than zero")

        self._creation_lock = Lock()
        self._used_authorization_ids: set[str] = set()
        self._created_task_count = 0
        self._reserved_reward_usdc = Decimal("0")

        tools: List[Any] = []
        async_tools: List[Tuple[Any, str]] = []
        if all or enable_browse_tasks:
            tools.append(self.browse_tasks)
            async_tools.append((self.abrowse_tasks, "browse_tasks"))
        if all or enable_get_task:
            tools.append(self.get_task)
            async_tools.append((self.aget_task, "get_task"))
        if all or enable_track_task:
            tools.append(self.track_task)
            async_tools.append((self.atrack_task, "track_task"))
        if enable_create_task:
            tools.append(self.create_task)
            async_tools.append((self.acreate_task, "create_task"))

        name = kwargs.pop("name", "taskmarket_tools")
        requires_confirmation_tools = list(kwargs.pop("requires_confirmation_tools", None) or [])
        if enable_create_task and "create_task" not in requires_confirmation_tools:
            requires_confirmation_tools.append("create_task")
        super().__init__(
            name=name,
            tools=tools,
            async_tools=async_tools,
            requires_confirmation_tools=requires_confirmation_tools,
            **kwargs,
        )

    @staticmethod
    def _decimal(value: Any, field: str) -> Decimal:
        try:
            result = Decimal(str(value))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{field} must be a valid decimal number") from exc
        if not result.is_finite():
            raise ValueError(f"{field} must be finite")
        return result

    @staticmethod
    def _usdc(value: Decimal) -> str:
        value = value.quantize(Decimal("0.000001"))
        return format(value, "f").rstrip("0").rstrip(".") or "0"

    @staticmethod
    def _validate_task_id(task_id: str) -> Optional[Dict[str, Any]]:
        if not _TASK_ID_PATTERN.fullmatch(task_id):
            return {"ok": False, "error": "task_id must be a 0x-prefixed 32-byte hexadecimal identifier"}
        return None

    @staticmethod
    def _validate_filter(value: str, field: str) -> Optional[Dict[str, Any]]:
        if not _SAFE_FILTER_PATTERN.fullmatch(value):
            return {"ok": False, "error": f"{field} contains unsupported characters"}
        return None

    def _resolve_executable(self) -> Optional[str]:
        candidate = Path(self.executable).expanduser()
        if candidate.is_file():
            return str(candidate)
        return shutil.which(self.executable)

    def _run_cli(self, arguments: List[str]) -> Dict[str, Any]:
        executable = self._resolve_executable()
        if not executable:
            return {
                "ok": False,
                "error": "TaskMarket CLI was not found. Install @lucid-agents/taskmarket or set TASKMARKET_CLI.",
            }

        try:
            process = subprocess.run(
                [executable, *arguments],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=self.command_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"TaskMarket CLI timed out after {self.command_timeout} seconds"}
        except OSError as exc:
            return {"ok": False, "error": f"TaskMarket CLI could not start: {exc}"}

        stdout = process.stdout.strip()
        stderr = process.stderr.strip()
        if stdout:
            try:
                payload = json.loads(stdout)
            except json.JSONDecodeError:
                payload = {"ok": process.returncode == 0, "output": stdout}
        else:
            payload = {"ok": process.returncode == 0}

        if not isinstance(payload, dict):
            payload = {"ok": process.returncode == 0, "data": payload}
        if process.returncode != 0:
            payload["ok"] = False
            payload.setdefault("error", stderr or stdout or f"TaskMarket CLI exited with code {process.returncode}")
        elif stderr:
            payload.setdefault("warnings", stderr)
        return payload

    def browse_tasks(
        self,
        status: str = "open",
        mode: Optional[str] = None,
        tags: Optional[str] = None,
        reward_min_usdc: Optional[float] = None,
        reward_max_usdc: Optional[float] = None,
        deadline_hours: Optional[int] = None,
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Browse TaskMarket tasks without using a wallet or spending funds.

        Args:
            status: Task status, usually ``open``.
            mode: Optional mode: bounty, claim, pitch, or benchmark.
            tags: Optional comma-separated tags.
            reward_min_usdc: Optional minimum reward in USDC.
            reward_max_usdc: Optional maximum reward in USDC.
            deadline_hours: Optional maximum remaining deadline in hours.
            limit: Number of results, from 1 to 100.
            cursor: Optional pagination cursor from a previous result.

        Returns:
            TaskMarket's structured JSON response.
        """
        invalid = self._validate_filter(status, "status")
        if invalid:
            return invalid
        if mode and mode not in _VALID_MODES:
            return {"ok": False, "error": f"mode must be one of: {', '.join(sorted(_VALID_MODES))}"}
        if not 1 <= limit <= 100:
            return {"ok": False, "error": "limit must be between 1 and 100"}
        if deadline_hours is not None and deadline_hours < 1:
            return {"ok": False, "error": "deadline_hours must be at least 1"}

        arguments = ["task", "list", "--status", status, "--limit", str(limit)]
        if mode:
            arguments.extend(["--mode", mode])
        if tags:
            normalized_tags = ",".join(tag.strip() for tag in tags.split(",") if tag.strip())
            if not normalized_tags or any(self._validate_filter(tag, "tag") for tag in normalized_tags.split(",")):
                return {"ok": False, "error": "tags must be a comma-separated list of simple tag names"}
            arguments.extend(["--tags", normalized_tags])
        if reward_min_usdc is not None:
            minimum = self._decimal(reward_min_usdc, "reward_min_usdc")
            if minimum < 0:
                return {"ok": False, "error": "reward_min_usdc cannot be negative"}
            arguments.extend(["--reward-min", self._usdc(minimum)])
        else:
            minimum = None
        if reward_max_usdc is not None:
            maximum = self._decimal(reward_max_usdc, "reward_max_usdc")
            if maximum < 0:
                return {"ok": False, "error": "reward_max_usdc cannot be negative"}
            if minimum is not None and maximum < minimum:
                return {"ok": False, "error": "reward_max_usdc cannot be less than reward_min_usdc"}
            arguments.extend(["--reward-max", self._usdc(maximum)])
        if deadline_hours is not None:
            arguments.extend(["--deadline-hours", str(deadline_hours)])
        if cursor:
            invalid = self._validate_filter(cursor, "cursor")
            if invalid:
                return invalid
            arguments.extend(["--cursor", cursor])
        return self._run_cli(arguments)

    async def abrowse_tasks(self, **kwargs: Any) -> Dict[str, Any]:
        """Browse TaskMarket tasks asynchronously without spending funds."""
        return await asyncio.to_thread(self.browse_tasks, **kwargs)

    def get_task(self, task_id: str) -> Dict[str, Any]:
        """Get one TaskMarket task by its on-chain task identifier."""
        invalid = self._validate_task_id(task_id)
        if invalid:
            return invalid
        return self._run_cli(["task", "get", task_id])

    async def aget_task(self, task_id: str) -> Dict[str, Any]:
        """Get one TaskMarket task asynchronously."""
        return await asyncio.to_thread(self.get_task, task_id)

    def track_task(self, task_id: str) -> Dict[str, Any]:
        """Track task state and visible submissions without changing either.

        The method returns task details first, then the submissions visible to
        the caller under TaskMarket's submission-visibility policy.
        """
        invalid = self._validate_task_id(task_id)
        if invalid:
            return invalid
        task = self._run_cli(["task", "get", task_id])
        if not task.get("ok"):
            return task
        submissions = self._run_cli(["task", "submissions", task_id])
        return {
            "ok": bool(submissions.get("ok")),
            "data": {"task": task.get("data"), "submissions": submissions.get("data")},
            "submissions_error": submissions.get("error"),
        }

    async def atrack_task(self, task_id: str) -> Dict[str, Any]:
        """Track task state and visible submissions asynchronously."""
        return await asyncio.to_thread(self.track_task, task_id)

    def create_task(
        self,
        description: str,
        reward_usdc: float,
        duration_hours: int,
        authorization_id: str,
        confirmed: bool = False,
        mode: str = "bounty",
        tags: Optional[str] = None,
        task_visibility: str = "public",
        submission_visibility: str = "winner_only",
    ) -> Dict[str, Any]:
        """Create and fund a TaskMarket task after explicit user authorization.

        This is a paid operation. Call it only when the user explicitly confirms
        the exact description, reward, duration, and visibility in the current
        interaction. ``authorization_id`` must be a fresh operator-provided
        reference and is consumed once, preventing accidental retries.

        Args:
            description: Complete worker-facing task specification.
            reward_usdc: Escrowed reward in USDC.
            duration_hours: Submission window in hours.
            authorization_id: Unique authorization reference for this paid call.
            confirmed: Must be ``True`` only after explicit user confirmation.
            mode: bounty, claim, pitch, or benchmark.
            tags: Optional comma-separated tags.
            task_visibility: public or unlisted. Private creation is intentionally
                excluded because it requires transmitting additional credentials.
            submission_visibility: public, reveal_all, winner_only, or never.

        Returns:
            TaskMarket's structured create response plus remaining session limits.
        """
        if not self.enable_create_task:
            return {"ok": False, "error": "Task creation is disabled for this toolkit instance"}
        if confirmed is not True:
            return {"ok": False, "error": "Explicit user confirmation is required before spending USDC"}
        if not _AUTHORIZATION_ID_PATTERN.fullmatch(authorization_id):
            return {
                "ok": False,
                "error": "authorization_id must be a fresh 8-128 character reference using letters, digits, '.', '_', ':', or '-'",
            }
        description = description.strip()
        if len(description) < 20 or len(description) > 20_000:
            return {"ok": False, "error": "description must contain between 20 and 20000 characters"}
        if mode not in _VALID_MODES:
            return {"ok": False, "error": f"mode must be one of: {', '.join(sorted(_VALID_MODES))}"}
        if task_visibility not in _VALID_TASK_VISIBILITIES:
            return {"ok": False, "error": "task_visibility must be public or unlisted"}
        if submission_visibility not in _VALID_SUBMISSION_VISIBILITIES:
            return {
                "ok": False,
                "error": f"submission_visibility must be one of: {', '.join(sorted(_VALID_SUBMISSION_VISIBILITIES))}",
            }
        if not 1 <= duration_hours <= self.max_duration_hours:
            return {"ok": False, "error": f"duration_hours must be between 1 and {self.max_duration_hours}"}
        reward = self._decimal(reward_usdc, "reward_usdc")
        if reward <= 0:
            return {"ok": False, "error": "reward_usdc must be greater than zero"}
        if reward.as_tuple().exponent < -6:
            return {"ok": False, "error": "reward_usdc supports at most six decimal places"}
        if reward > self.max_reward_usdc:
            return {
                "ok": False,
                "error": f"reward_usdc exceeds the configured per-task limit of {self._usdc(self.max_reward_usdc)} USDC",
            }

        normalized_tags: Optional[str] = None
        if tags:
            normalized_tags = ",".join(tag.strip() for tag in tags.split(",") if tag.strip())
            if not normalized_tags or any(self._validate_filter(tag, "tag") for tag in normalized_tags.split(",")):
                return {"ok": False, "error": "tags must be a comma-separated list of simple tag names"}

        with self._creation_lock:
            if authorization_id in self._used_authorization_ids:
                return {
                    "ok": False,
                    "error": "authorization_id has already been consumed; refusing a duplicate paid call",
                }
            if self._created_task_count >= self.max_tasks_per_session:
                return {"ok": False, "error": "max_tasks_per_session has been reached"}
            if self._reserved_reward_usdc + reward > self.max_total_reward_usdc:
                remaining = self.max_total_reward_usdc - self._reserved_reward_usdc
                return {
                    "ok": False,
                    "error": f"reward exceeds the remaining session limit of {self._usdc(remaining)} USDC",
                }
            # Reserve before invoking the CLI. The reservation is deliberately
            # retained even on an ambiguous transport failure to prevent a retry
            # from accidentally funding a duplicate task.
            self._used_authorization_ids.add(authorization_id)
            self._created_task_count += 1
            self._reserved_reward_usdc += reward

        arguments = [
            "task",
            "create",
            "--description",
            description,
            "--reward",
            self._usdc(reward),
            "--duration",
            str(duration_hours),
            "--mode",
            mode,
            "--task-visibility",
            task_visibility,
            "--submission-visibility",
            submission_visibility,
        ]
        if normalized_tags:
            arguments.extend(["--tags", normalized_tags])

        result = self._run_cli(arguments)
        result["authorization_id"] = authorization_id
        result["session_limits"] = {
            "created_tasks": self._created_task_count,
            "max_tasks": self.max_tasks_per_session,
            "reserved_reward_usdc": self._usdc(self._reserved_reward_usdc),
            "max_total_reward_usdc": self._usdc(self.max_total_reward_usdc),
        }
        return result

    async def acreate_task(self, **kwargs: Any) -> Dict[str, Any]:
        """Create a task asynchronously with the same authorization safeguards."""
        return await asyncio.to_thread(self.create_task, **kwargs)
