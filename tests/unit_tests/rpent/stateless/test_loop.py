# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for StatelessCodeLoop end-to-end execution with fakes."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import DashboardEvent, NullDashboardEventSink
from rpent.session import EnvState
from rpent.stateless.contracts import BackendTurnResult, TurnImage
from rpent.stateless.history import FEEDBACK_POLICY, HISTORY_INPUT_POLICY
from rpent.stateless.loop import StatelessCodeLoop
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[DashboardEvent] = []

    def emit(self, event: DashboardEvent) -> None:
        self.events.append(event)


class _FakeBackend:
    transport_name = "fake"
    model_name = "fake-v1"

    def __init__(self, turns: Sequence[BackendTurnResult]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.cancelled = False

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.calls.append(
            {
                "turn": turn,
                "next_cell_index": next_cell_index,
                "system_prompt": system_prompt,
                "user_text": user_text,
                "context": json.loads(user_text),
                "images": list(images),
                "timeout_s": timeout_s,
            }
        )
        return self._turns.pop(0)

    def cancel(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        self.closed = True


class _FakeRobotToolkit(Toolkit):
    def __init__(self, root: Path, *, observe_error: str | None = None) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.step = 0
        self.observe_calls = 0
        self.observe_error = observe_error
        self.add_tools((self.observe, self.move_pose, self.ground, self.data_state))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        self.observe_calls += 1
        if self.observe_error:
            return ToolResult(data={"error": self.observe_error})
        return ToolResult(
            data={
                "state": {
                    "schema": "demo.current_state.v1",
                    "task": "move to goal",
                    "step": self.step,
                    "observation_id": f"sensor_{self.observe_calls:03d}",
                },
                "images": [
                    {
                        "camera": "front",
                        "observation_id": f"sensor_{self.observe_calls:03d}",
                        "width": 512,
                        "height": 512,
                    },
                    {
                        "camera": "hand",
                        "observation_id": f"sensor_{self.observe_calls:03d}",
                        "width": 512,
                        "height": 512,
                    },
                ],
            },
            images=[
                f"\x89PNG-front-{self.observe_calls}".encode(),
                f"\x89PNG-hand-{self.observe_calls}".encode(),
            ],
        )

    @tool(readonly=True)
    def ground(self, pixel_xy: list[int]) -> ToolResult:
        return ToolResult(
            data={
                "result": {
                    "status": "completed",
                    "pixel_xy": pixel_xy,
                    "world_xyz": [0.1, 0.2, 0.3],
                },
                "state": {"step": self.step},
            }
        )

    @tool
    def move_pose(self, xyz: list[float], succeed: bool = False) -> ToolResult:
        self.step += 1
        payload: dict[str, Any] = {
            "result": {"status": "completed", "xyz": xyz, "steps_used": 10},
            "state": {"step": self.step, "robot": {"eef": xyz}},
        }
        if succeed:
            payload["_finish"] = True
            payload["status"] = "success"
            payload["summary"] = "reached goal"
            payload["stop_reason"] = "native_task_success"
        return ToolResult(data=payload)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        return ToolResult(data={"step": self.step})

    @tool(readonly=True)
    def finish(self, status: str, summary: str) -> ToolResult:
        return ToolResult(
            data={
                "result": {"status": "completed", "summary": summary},
                "state": {"step": self.step},
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish_requested",
            }
        )

    def get_env_state(self, *, command, result, elapsed_s):
        return ToolResult(data=result)


def _bind_inprocess_executor(
    policy: CodePolicyTools,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[str, int], dict[str, Any]],
) -> None:
    cell_counter = 0

    def fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
        nonlocal cell_counter
        cell_counter += 1
        extra = handler(code, cell_counter)
        return {
            "stdout": f"PRIVATE_STDOUT_CELL_{cell_counter}\n",
            "stderr": f"PRIVATE_STDERR_CELL_{cell_counter}\n",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "cell": cell_counter,
            "source_file": f"cell_{cell_counter:06d}.py",
            "elapsed_s": 0.05,
            **extra,
        }

    monkeypatch.setattr(policy._session, "execute", fake_execute)


def test_stateless_loop_multi_turn_history_artifacts_and_native_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=600.0,
        max_calls=32,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        if cell_num == 1:
            policy._dispatch("data_state", {})
            policy._dispatch("ground", {"pixel_xy": [100, 200]})
            policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3], "succeed": False})
            return {}
        policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.2], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)

    backend = _FakeBackend(
        [
            BackendTurnResult(
                code="data.state()\nrobo.ground(pixel_xy=[100, 200])\nrobo.move_pose(xyz=[0.1, 0.2, 0.3])",
                accepted_cell={"accepted": True, "cell_id": "cell_000001"},
                tool_call_id="tc_1",
                input_tokens=1000,
                cached_input_tokens=400,
                output_tokens=50,
                requests=1,
            ),
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.1, 0.2, 0.2], succeed=True)",
                accepted_cell={"accepted": True, "cell_id": "cell_000002"},
                tool_call_id="tc_2",
                input_tokens=1200,
                cached_input_tokens=500,
                output_tokens=60,
                requests=1,
            ),
        ]
    )
    sink = _RecordingSink()
    loop = StatelessCodeLoop(
        backend=backend,
        output_dir=tmp_path,
        max_cells=10,
        dashboard_events=sink,
    )
    try:
        result = loop.solve(
            system_prompt="SYSTEM_PROMPT",
            user_message="ignored when observe exists",
            toolkit=policy,
            max_turns=10,
        )
    finally:
        policy.close()

    assert backend.closed is True
    assert result.error is None
    assert result.stop_reason == "native_task_success"
    assert result.finish_result is not None
    assert result.finish_result["_finish"] is True
    assert result.finish_result["stop_reason"] == "native_task_success"
    assert result.stats["turns_used"] == 2
    assert result.stats["cells_executed"] == 2
    assert (
        result.stats["tool_calls"] == 3
    )  # 2 in cell 1 (data_state excluded) + 1 in cell 2
    assert result.stats["total_input_tokens"] == 2200
    assert result.stats["total_cached_input_tokens"] == 900
    assert result.stats["total_output_tokens"] == 110
    assert robot.observe_calls == 2

    # Turn 1 received initial step 0 observation + 2 labeled images + empty history.
    t1 = backend.calls[0]
    assert t1["context"]["state"]["step"] == 0
    assert t1["context"]["state"]["step_feedback"] == []
    assert t1["context"]["session_history"] == []
    assert t1["context"]["history_policy"] == HISTORY_INPUT_POLICY
    assert t1["context"]["feedback_policy"] == FEEDBACK_POLICY
    assert t1["context"]["budget"]["task_cells_remaining"] == 10
    assert len(t1["images"]) == 2
    assert (
        "Current camera: front; observation_id=sensor_001; image_width=512, image_height=512"
        in t1["images"][0].label
    )

    # Turn 2 received updated step 1 observation, single-copy history, and NO stdout/stderr.
    t2 = backend.calls[1]
    assert "PRIVATE_STDOUT" not in t2["user_text"]
    assert "PRIVATE_STDERR" not in t2["user_text"]
    assert t2["context"]["state"]["step"] == 1
    assert t2["context"]["budget"]["task_cells_executed"] == 1
    assert t2["context"]["budget"]["task_cells_remaining"] == 9
    assert len(t2["context"]["session_history"]) == 1
    assert t2["context"]["session_history"][0]["act_range"] == [0, 2]
    assert [e["act"]["primitive"] for e in t2["context"]["state"]["step_feedback"]] == [
        "ground",
        "move_pose",
    ]
    # Repeated state snapshot inside move_pose call receipt was stripped.
    assert "state" not in t2["context"]["state"]["step_feedback"][1]["result"]
    assert "robot" not in t2["context"]["state"]["step_feedback"][1]["result"]

    # Check persisted stateless artifacts (no raw PNG bytes in turn JSON).
    turn1_artifact = json.loads(
        (tmp_path / "stateless" / "turn_0001.json").read_text(encoding="utf-8")
    )
    assert "request_text" in turn1_artifact
    assert "\x89PNG" not in json.dumps(turn1_artifact)
    assert turn1_artifact["code"].startswith("data.state()")

    report = json.loads(
        (tmp_path / "stateless" / "report.json").read_text(encoding="utf-8")
    )
    assert report["stop_reason"] == "native_task_success"
    assert report["cells"] == 2
    assert report["calls"] == 3
    assert report["tokens"]["input"] == 2200
    assert report["tokens"]["cached_input"] == 900
    assert len(sink.events) >= 4


def test_stateless_loop_stops_on_cell_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )
    _bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda code, n: (
            (policy._dispatch("move_pose", {"xyz": [0.0, 0.0, 0.0]}) and {}) or {}
        ),
    )
    backend = _FakeBackend(
        [
            BackendTurnResult(code="robo.move_pose(xyz=[0,0,0])", requests=1),
            BackendTurnResult(code="robo.move_pose(xyz=[0,0,0])", requests=1),
        ]
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=2)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=10
        )
    finally:
        policy.close()

    assert result.stop_reason == "cell_budget"
    assert result.error is None
    assert result.finish_result is None
    assert result.stats["cells_executed"] == 2


def test_stateless_loop_stops_on_model_returned_without_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )
    backend = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="no_code",
                assistant_text="I'm stuck",
                error="expected exactly one python tool call; got []",
                requests=1,
            )
        ]
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "model_returned_without_code"
    assert result.stats["cells_executed"] == 0
    assert result.stats["turns_used"] == 1
    report = json.loads((tmp_path / "stateless" / "report.json").read_text())
    assert report["stop_detail"] == "expected exactly one python tool call; got []"


def test_stateless_loop_fails_closed_on_token_window_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )
    backend = _FakeBackend([BackendTurnResult(code="x = 1")])
    loop = StatelessCodeLoop(
        backend=backend,
        output_dir=tmp_path,
        max_cells=5,
        max_input_tokens=10,
    )
    try:
        result = loop.solve(
            system_prompt="A" * 300, user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "token_window_exceeded"
    assert result.error is not None and "token_window_exceeded" in result.error
    assert backend.calls == []
    assert result.stats["turns_used"] == 0


def test_stateless_loop_reports_host_error_when_observe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot", observe_error="camera disconnected")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )
    backend = _FakeBackend([])
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "host_error"
    assert "camera disconnected" in (result.error or "")
    assert backend.calls == []


def test_stateless_loop_cancel_during_observe_avoids_backend_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import queue

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )
    q: queue.Queue[str | None] = queue.Queue()
    orig_exec_host = policy.execute_host_tool

    def cancel_during_observe(
        name: str, arguments: dict[str, Any] | None = None
    ) -> ToolResult:
        # Simulate external cancel arriving while observe() is running.
        if name == "observe":
            q.put(None)
            import time

            time.sleep(0.2)
        return orig_exec_host(name, arguments)

    monkeypatch.setattr(policy, "execute_host_tool", cancel_during_observe)
    backend = _FakeBackend([BackendTurnResult(code="x = 1")])
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS",
            user_message="task",
            toolkit=policy,
            max_turns=5,
            input_queue=q,
        )
    finally:
        policy.close()

    assert result.stop_reason == "cancelled"
    assert result.error is None
    assert backend.calls == []
    assert result.stats["turns_used"] == 0


def test_stateless_loop_tool_cancelled_does_not_reuse_previous_cell_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3], "succeed": False})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)

    orig_execute_tool = policy.execute_tool
    python_calls = 0

    def cancel_on_second_python(name: str, input_dict: dict[str, Any]) -> ToolResult:
        nonlocal python_calls
        if name == "python":
            python_calls += 1
            if python_calls == 2:
                policy.cancel_active_and_wait()
        return orig_execute_tool(name, input_dict)

    monkeypatch.setattr(policy, "execute_tool", cancel_on_second_python)

    backend = _FakeBackend(
        [
            BackendTurnResult(code="robo.move_pose(xyz=[0.1, 0.2, 0.3])", requests=1),
            BackendTurnResult(code="robo.move_pose(xyz=[0.4, 0.5, 0.6])", requests=1),
        ]
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "cancelled"
    assert result.stats["cells_executed"] == 1
    assert result.stats["tool_calls"] == 1  # Cell 1's call must NOT be double-counted.
    turn2 = json.loads((tmp_path / "stateless" / "turn_0002.json").read_text())
    assert turn2["stop_reason"] == "cancelled"
    assert turn2["execution"] is None


def test_stateless_loop_exception_timeout_namespace_epoch_and_act_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        if cell_num == 1:
            policy._dispatch("ground", {"pixel_xy": [10, 20]})
            return {
                "exception": {
                    "type": "ValueError",
                    "message": "bad value",
                    "traceback": "...",
                }
            }
        if cell_num == 2:
            policy._dispatch("move_pose", {"xyz": [0.1, 0.1, 0.1], "succeed": False})
            policy._session._namespace_epoch += 1
            return {
                "interrupted": True,
                "timed_out": True,
                "namespace_reset": True,
                "exception": {
                    "type": "TimeoutError",
                    "message": "exceeded limit",
                    "traceback": "",
                },
            }
        policy._dispatch("move_pose", {"xyz": [0.2, 0.2, 0.2], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)

    backend = _FakeBackend(
        [
            BackendTurnResult(
                code="robo.ground(pixel_xy=[10,20]); raise ValueError('bad')",
                requests=1,
            ),
            BackendTurnResult(code="robo.move_pose(xyz=[0.1,0.1,0.1])", requests=1),
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.2,0.2,0.2], succeed=True)", requests=1
            ),
        ]
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "native_task_success"
    assert result.stats["cells_executed"] == 3
    assert result.stats["tool_calls"] == 3
    # Turn 2 sees cell 1 exception and epoch 0; Turn 3 sees cell 2 timeout/reset and epoch 1.
    t2_ctx = backend.calls[1]["context"]
    assert t2_ctx["namespace_epoch"] == 0
    assert t2_ctx["session_history"][0]["stop_reason"] == "python_exception"
    assert t2_ctx["session_history"][0]["act_range"] == [0, 1]

    t3_ctx = backend.calls[2]["context"]
    assert t3_ctx["namespace_epoch"] == 1
    assert t3_ctx["session_history"][1]["stop_reason"] == "python_timeout"
    assert t3_ctx["session_history"][1]["namespace_reset"] is True
    assert t3_ctx["session_history"][1]["act_range"] == [1, 2]
    assert len(t3_ctx["state"]["step_feedback"]) == 2


def test_stateless_loop_classifies_act_call_limit_and_worker_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from rpent.stateless.loop import _classify_cell_stop_reason

    assert (
        _classify_cell_stop_reason({"interrupted": True}, None) == "worker_interrupted"
    )
    assert _classify_cell_stop_reason({"timed_out": True}, None) == "python_timeout"
    assert (
        _classify_cell_stop_reason(
            {"act_call_limit_reached": True, "exception": {"type": "RuntimeError"}},
            None,
        )
        == "act_call_limit"
    )
    assert (
        _classify_cell_stop_reason({"exception": {"type": "ValueError"}}, None)
        == "python_exception"
    )
    assert _classify_cell_stop_reason({}, None) == "cell_complete"

    # End-to-end through CodePolicyTools._dispatch when exceeding max_calls=2.
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path,
        max_calls=2,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        if cell_num == 1:
            policy._dispatch("ground", {"pixel_xy": [1, 2]})
            policy._dispatch("ground", {"pixel_xy": [3, 4]})
            try:
                policy._dispatch("ground", {"pixel_xy": [5, 6]})
            except RuntimeError as exc:
                return {"exception": {"type": "RuntimeError", "message": str(exc)}}
            return {}
        policy._dispatch("move_pose", {"xyz": [0.2, 0.2, 0.2], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)
    backend = _FakeBackend(
        [
            BackendTurnResult(code="call_3_times()", requests=1),
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.2,0.2,0.2], succeed=True)", requests=1
            ),
        ]
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path, max_cells=5)
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "native_task_success"
    t2_ctx = backend.calls[1]["context"]
    assert t2_ctx["session_history"][0]["stop_reason"] == "act_call_limit"
    assert t2_ctx["session_history"][0]["primitive_call_count"] == 2


def test_stateless_loop_retries_transient_turn_failures_with_same_state_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)

    backend = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex submission timed out after 1200s (Selected model is at capacity)",
                retryable=True,
                elapsed_s=12.5,
                metadata={"retries": 1},
            ),
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex submission timed out after 1200s",
                retryable=True,
                elapsed_s=11.0,
                metadata={"retries": 2},
            ),
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.1, 0.2, 0.3], succeed=True)",
                accepted_cell={"accepted": True, "cell_id": "cell_000001"},
                tool_call_id="tc_ok",
                input_tokens=500,
                output_tokens=40,
                requests=1,
                elapsed_s=2.0,
            ),
        ]
    )
    loop = StatelessCodeLoop(
        backend=backend,
        output_dir=tmp_path,
        max_cells=5,
        turn_retries=3,
        turn_retry_backoff_s=0.0,
    )
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "native_task_success"
    assert result.error is None
    assert result.stats["cells_executed"] == 1
    assert result.stats["turns_used"] == 1
    assert result.stats["transient_retries"] == 2
    # observe() was only called ONCE for Turn 1; all 3 attempts received the exact same request_text.
    assert robot.observe_calls == 1
    assert len(backend.calls) == 3
    assert (
        backend.calls[0]["user_text"]
        == backend.calls[1]["user_text"]
        == backend.calls[2]["user_text"]
    )
    assert all(c["turn"] == 1 and c["next_cell_index"] == 1 for c in backend.calls)

    turn1 = json.loads((tmp_path / "stateless" / "turn_0001.json").read_text())
    assert turn1["transient_retries"] == 2
    assert len(turn1["turn_attempts"]) == 3
    assert turn1["turn_attempts"][0]["retryable"] is True
    assert turn1["turn_attempts"][0]["elapsed_s"] == 12.5
    assert turn1["turn_attempts"][2]["status"] == "completed"

    report = json.loads((tmp_path / "stateless" / "report.json").read_text())
    assert report["stop_reason"] == "native_task_success"
    assert report["transient_retries"] == 2


def test_stateless_loop_exhausts_transient_retries_and_sets_stop_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot, output_dir=tmp_path, exclude_tools=("observe",), finish_any_tool=True
    )

    backend = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error=f"Codex submission timed out #{i}",
                retryable=True,
                elapsed_s=1.0,
            )
            for i in range(1, 5)
        ]
    )
    loop = StatelessCodeLoop(
        backend=backend,
        output_dir=tmp_path,
        max_cells=5,
        turn_retries=3,
        turn_retry_backoff_s=0.0,
    )
    try:
        result = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert result.stop_reason == "host_error"
    assert result.stats["cells_executed"] == 0
    assert result.stats["transient_retries"] == 3
    assert len(backend.calls) == 4  # 1 initial + 3 retries

    turn1 = json.loads((tmp_path / "stateless" / "turn_0001.json").read_text())
    assert turn1["transient_retries"] == 3
    assert len(turn1["turn_attempts"]) == 4
    assert turn1["stop_detail"] == "transient_retries_exhausted"

    report = json.loads((tmp_path / "stateless" / "report.json").read_text())
    assert report["stop_reason"] == "host_error"
    assert report["stop_detail"] == "transient_retries_exhausted"
    assert report["transient_retries"] == 3


def test_stateless_loop_never_retries_cancel_or_protocol_or_invalid_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import queue

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. Cancelled backend result must NOT retry.
    robot1 = _FakeRobotToolkit(tmp_path / "r1")
    policy1 = CodePolicyTools(
        robot1,
        output_dir=tmp_path / "p1",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b1 = _FakeBackend(
        [
            BackendTurnResult(code=None, status="cancelled", error="cancelled"),
            BackendTurnResult(code="x = 1"),
        ]
    )
    try:
        res1 = StatelessCodeLoop(
            backend=b1,
            output_dir=tmp_path / "p1",
            max_cells=5,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy1, max_turns=5)
    finally:
        policy1.close()
    assert res1.stop_reason == "cancelled"
    assert len(b1.calls) == 1
    assert res1.stats["transient_retries"] == 0

    # 2. Cancel arriving during retry backoff interrupts immediately without a 2nd attempt.
    robot2 = _FakeRobotToolkit(tmp_path / "r2")
    policy2 = CodePolicyTools(
        robot2,
        output_dir=tmp_path / "p2",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    q: queue.Queue[str | None] = queue.Queue()

    class _CancelAfterFirstBackend(_FakeBackend):
        def submit_turn(self, **kwargs):
            out = super().submit_turn(**kwargs)
            q.put(None)
            return out

    b2 = _CancelAfterFirstBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex submission timed out",
                retryable=True,
            ),
            BackendTurnResult(code="x = 1"),
        ]
    )
    try:
        res2 = StatelessCodeLoop(
            backend=b2,
            output_dir=tmp_path / "p2",
            max_cells=5,
            turn_retries=3,
            turn_retry_backoff_s=10.0,
        ).solve(
            system_prompt="SYS",
            user_message="task",
            toolkit=policy2,
            max_turns=5,
            input_queue=q,
        )
    finally:
        policy2.close()
    assert res2.stop_reason == "cancelled"
    assert len(b2.calls) == 1

    # 3. Protocol / terminal confirmation violation (non_retryable) must NOT retry.
    robot3 = _FakeRobotToolkit(tmp_path / "r3")
    policy3 = CodePolicyTools(
        robot3,
        output_dir=tmp_path / "p3",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b3 = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex accepted code lacked confirmed terminal state",
                retryable=False,
                metadata={"non_retryable": True},
            ),
            BackendTurnResult(code="x = 1"),
        ]
    )
    try:
        res3 = StatelessCodeLoop(
            backend=b3,
            output_dir=tmp_path / "p3",
            max_cells=5,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy3, max_turns=5)
    finally:
        policy3.close()
    assert res3.stop_reason == "host_error"
    assert len(b3.calls) == 1
    report3 = json.loads((tmp_path / "p3" / "stateless" / "report.json").read_text())
    assert report3["stop_detail"] is None
    assert report3["transient_retries"] == 0


def test_stateless_loop_fast_retries_codex_capacity_event_and_records_split_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.unit_tests.rpent.stateless.test_backends import _install_fake_codex_sdk

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. End-to-end with CodexStatelessBackend: 1 will_retry event -> immediate
    # interrupt -> backoff (0s in test) -> resubmit -> executes cell & continues.
    asyncio_mod, _ = _install_fake_codex_sdk(monkeypatch, None)
    attempt = 0
    seen_threads: list[str] = []
    interrupted_turns: list[str] = []

    class _TurnCapacityOnce:
        id = "turn_cap_1"

        async def interrupt(self) -> None:
            interrupted_turns.append(self.id)

        async def stream(self):
            yield {
                "method": "error",
                "payload": {
                    "will_retry": True,
                    "error": {
                        "message": "Reconnecting... 1/5",
                        "additional_details": "Selected model is at capacity.",
                    },
                },
            }
            await asyncio_mod.sleep(10.0)

    class _TurnSubmitCode:
        def __init__(self, code: str, turn_id: str) -> None:
            self._code = code
            self.id = turn_id

        async def interrupt(self) -> None:
            interrupted_turns.append(self.id)

        async def stream(self):
            res = codex_backend._submission.submit("python", {"code": self._code})
            assert res["accepted"] is True
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "id": f"tc_{self.id}",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": self._code},
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        def __init__(self, idx: int) -> None:
            self.id = f"thread_{idx}"
            self._idx = idx
            seen_threads.append(self.id)

        async def turn(self, inputs, **kwargs):
            if self._idx == 1:
                return _TurnCapacityOnce()
            if self._idx == 2:
                return _TurnSubmitCode(
                    "robo.move_pose(xyz=[0.1, 0.2, 0.3])", "turn_ok_1"
                )
            return _TurnSubmitCode(
                "robo.finish(status='success', summary='done')", "turn_ok_2"
            )

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            nonlocal attempt
            attempt += 1
            return _FakeThread(attempt)

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    from rpent.stateless.backends import CodexStatelessBackend

    robot = _FakeRobotToolkit(tmp_path / "r_e2e")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "p_e2e",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    codex_backend = CodexStatelessBackend(output_dir=tmp_path / "p_e2e", timeout_s=60.0)
    try:
        loop = StatelessCodeLoop(
            backend=codex_backend,
            output_dir=tmp_path / "p_e2e",
            max_cells=5,
            capacity_fast_retries=5,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        )
        res = loop.solve(
            system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish_requested"
    assert res.finish_result is not None
    assert res.finish_result["status"] == "success"
    assert robot.observe_calls == 2
    assert robot.step == 1
    assert "turn_cap_1" in interrupted_turns
    assert len(seen_threads) == 3
    assert res.stats["capacity_fast_retries"] == 1
    assert res.stats["timeout_or_other_retries"] == 0
    assert res.stats["transient_retries"] == 1

    report_e2e = json.loads(
        (tmp_path / "p_e2e" / "stateless" / "report.json").read_text()
    )
    assert report_e2e["capacity_fast_retries"] == 1
    assert report_e2e["timeout_or_other_retries"] == 0
    assert report_e2e["transient_retries"] == 1
    turn1 = json.loads(
        (tmp_path / "p_e2e" / "stateless" / "turn_0001.json").read_text()
    )
    assert turn1["capacity_fast_retries"] == 1
    assert turn1["timeout_or_other_retries"] == 0
    assert len(turn1["turn_attempts"]) == 2
    assert turn1["turn_attempts"][0]["retry_kind"] == "capacity_fast_retry"

    # 2. Mixed capacity fast retry + timeout retry -> separate counters & jitter range.
    robot2 = _FakeRobotToolkit(tmp_path / "r_mix")
    policy2 = CodePolicyTools(
        robot2,
        output_dir=tmp_path / "p_mix",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b_mix = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex turn 1 aborted on upstream retry event",
                retryable=True,
                metadata={"retry_kind": "capacity_fast_retry"},
            ),
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex submission timed out after 1200s",
                retryable=True,
            ),
            BackendTurnResult(code="robo.finish(status='success', summary='ok')"),
        ]
    )
    try:
        loop_mix = StatelessCodeLoop(
            backend=b_mix,
            output_dir=tmp_path / "p_mix",
            max_cells=5,
            capacity_fast_retries=5,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        )
        res_mix = loop_mix.solve(
            system_prompt="SYS", user_message="task", toolkit=policy2, max_turns=5
        )
    finally:
        policy2.close()
    assert res_mix.stop_reason == "finish_requested"
    assert res_mix.stats["capacity_fast_retries"] == 1
    assert res_mix.stats["timeout_or_other_retries"] == 1
    assert res_mix.stats["transient_retries"] == 2
    assert len(b_mix.calls) == 3
    assert (
        b_mix.calls[0]["user_text"]
        == b_mix.calls[1]["user_text"]
        == b_mix.calls[2]["user_text"]
    )

    # Backoff jitter stays within [backoff, backoff + min(5, 0.25 * backoff)].
    jitter_loop = StatelessCodeLoop(
        backend=b_mix,
        output_dir=tmp_path / "p_jit",
        turn_retry_backoff_s=30.0,
    )
    samples = [jitter_loop._retry_backoff_seconds() for _ in range(20)]
    assert all(30.0 <= s <= 35.0 for s in samples)

    # 3. Exhausting capacity_fast_retries stops with capacity_fast_retries_exhausted.
    robot3 = _FakeRobotToolkit(tmp_path / "r_cap_ex")
    policy3 = CodePolicyTools(
        robot3,
        output_dir=tmp_path / "p_cap_ex",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b_ex = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error=f"capacity abort {i}",
                retryable=True,
                metadata={"retry_kind": "capacity_fast_retry"},
            )
            for i in range(4)
        ]
    )
    try:
        res_ex = StatelessCodeLoop(
            backend=b_ex,
            output_dir=tmp_path / "p_cap_ex",
            max_cells=5,
            capacity_fast_retries=2,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy3, max_turns=5)
    finally:
        policy3.close()
    assert res_ex.stop_reason == "host_error"
    assert len(b_ex.calls) == 3
    report_ex = json.loads(
        (tmp_path / "p_cap_ex" / "stateless" / "report.json").read_text()
    )
    assert report_ex["stop_detail"] == "capacity_fast_retries_exhausted"
    assert report_ex["capacity_fast_retries"] == 2
    assert report_ex["timeout_or_other_retries"] == 0
    assert report_ex["transient_retries"] == 2


def test_stateless_loop_stops_cleanly_with_wall_budget_exhausted_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. Insufficient remaining wall budget to retry -> does NOT sleep/retry, writes report.
    robot = _FakeRobotToolkit(tmp_path / "r_wall")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "p_wall",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    backend = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="Codex turn 1 aborted on capacity",
                retryable=True,
                metadata={"retry_kind": "capacity_fast_retry"},
            ),
            BackendTurnResult(code="robo.finish(status='success', summary='too late')"),
        ]
    )
    try:
        res = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "p_wall",
            max_cells=5,
            turn_timeout_s=1200.0,
            wall_timeout_s=40.0,
            min_attempt_budget_s=20.0,
            capacity_fast_retries=5,
            turn_retries=3,
            turn_retry_backoff_s=30.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5)
    finally:
        policy.close()

    assert res.stop_reason == "wall_budget_exhausted"
    # Only 1 attempt executed; retry was skipped because remaining (~40s) - backoff (>=30s) <= 20s.
    assert len(backend.calls) == 1
    # Attempt timeout was clamped to <= remaining wall budget (not 1200s).
    assert backend.calls[0]["timeout_s"] <= 40.0
    report = json.loads((tmp_path / "p_wall" / "stateless" / "report.json").read_text())
    assert report["stop_reason"] == "wall_budget_exhausted"
    assert report["wall_timeout_s"] == 40.0
    assert "insufficient episode wall budget for retry" in (report["stop_detail"] or "")
    turn1 = json.loads(
        (tmp_path / "p_wall" / "stateless" / "turn_0001.json").read_text()
    )
    assert turn1["stop_reason"] == "wall_budget_exhausted"
    assert turn1["capacity_fast_retries"] == 0
    assert turn1["timeout_or_other_retries"] == 0
    assert len(turn1["turn_attempts"]) == 1


def test_stateless_loop_retries_direct_codex_capacity_and_network_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from rpent.stateless.backends import CodexStatelessBackend
    from tests.unit_tests.rpent.stateless.test_backends import _install_fake_codex_sdk

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    _install_fake_codex_sdk(monkeypatch, None)
    attempt = 0

    class _DirectCapacityTurn:
        id = "t_direct_cap"

        async def interrupt(self) -> None:
            pass

        async def stream(self):
            yield {
                "method": "error",
                "payload": {
                    "will_retry": False,
                    "error": {
                        "codex_error_info": "serverOverloaded",
                        "message": "Selected model is at capacity. Please try a different model.",
                    },
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {
                    "turn": {
                        "status": "failed",
                        "error": {
                            "codex_error_info": "serverOverloaded",
                            "message": "Selected model is at capacity. Please try a different model.",
                        },
                    }
                },
            }

    class _DirectNetworkTurn:
        id = "t_direct_net"

        async def interrupt(self) -> None:
            pass

        async def stream(self):
            yield {
                "method": "error",
                "payload": {
                    "will_retry": False,
                    "error": {
                        "additional_details": "workspace routing discovery failed",
                        "codex_error_info": {"response_stream_disconnected": {}},
                        "message": "stream disconnected before completion",
                    },
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {
                    "turn": {
                        "status": "failed",
                        "error": {
                            "additional_details": "workspace routing discovery failed",
                            "message": "stream disconnected before completion",
                        },
                    }
                },
            }

    class _SuccessTurn:
        id = "t_direct_ok"

        async def interrupt(self) -> None:
            pass

        async def stream(self):
            code = "robo.finish(status='success', summary='recovered')"
            sub_res = codex_backend._submission.submit("python", {"code": code})
            assert sub_res["accepted"] is True
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "id": "tc_ok",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": code},
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        def __init__(self, idx: int) -> None:
            self.id = f"th_direct_{idx}"
            self._idx = idx

        async def turn(self, inputs, **kwargs):
            if self._idx == 1:
                return _DirectCapacityTurn()
            if self._idx == 2:
                return _DirectNetworkTurn()
            return _SuccessTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            nonlocal attempt
            attempt += 1
            return _FakeThread(attempt)

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex

    robot = _FakeRobotToolkit(tmp_path / "r_direct")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "p_direct",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    codex_backend = CodexStatelessBackend(
        output_dir=tmp_path / "p_direct", timeout_s=60.0
    )
    try:
        res = StatelessCodeLoop(
            backend=codex_backend,
            output_dir=tmp_path / "p_direct",
            max_cells=5,
            capacity_fast_retries=5,
            turn_retries=3,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5)
    finally:
        policy.close()

    assert res.stop_reason == "finish_requested"
    assert robot.observe_calls == 1
    assert res.stats["capacity_fast_retries"] == 1
    assert res.stats["timeout_or_other_retries"] == 1
    assert res.stats["transient_retries"] == 2
    report = json.loads(
        (tmp_path / "p_direct" / "stateless" / "report.json").read_text()
    )
    assert report["capacity_fast_retries"] == 1
    assert report["timeout_or_other_retries"] == 1
    assert report["transient_retries"] == 2
    turn1 = json.loads(
        (tmp_path / "p_direct" / "stateless" / "turn_0001.json").read_text()
    )
    assert [a["retry_kind"] for a in turn1["turn_attempts"]] == [
        "capacity_fast_retry",
        "timeout_or_other",
        None,
    ]


def test_stateless_loop_unbounded_capacity_retries_and_exponential_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. Exponential backoff: 30 -> 60 -> 120 -> 240 -> 240 (+ jitter [0, 5]).
    b_dummy = _FakeBackend([])
    exp_loop = StatelessCodeLoop(
        backend=b_dummy,
        output_dir=tmp_path / "p_exp",
        turn_retry_backoff_s=30.0,
        turn_retry_max_backoff_s=240.0,
    )
    assert exp_loop.capacity_fast_retries is None
    assert exp_loop.turn_retries == 3
    for idx, expected_base in enumerate((30.0, 60.0, 120.0, 240.0, 240.0, 240.0)):
        samples = [exp_loop._retry_backoff_seconds(idx) for _ in range(10)]
        assert all(expected_base <= s <= expected_base + 5.0 for s in samples)

    # 2. Default capacity_fast_retries=None survives >5 consecutive capacity hits and succeeds.
    robot = _FakeRobotToolkit(tmp_path / "r_unbounded")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "p_unbounded",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b_many = _FakeBackend(
        [
            *[
                BackendTurnResult(
                    code=None,
                    status="error",
                    error=f"Selected model is at capacity ({i})",
                    retryable=True,
                    metadata={"retry_kind": "capacity_fast_retry"},
                )
                for i in range(8)
            ],
            BackendTurnResult(code="robo.finish(status='success', summary='survived')"),
        ]
    )
    try:
        res = StatelessCodeLoop(
            backend=b_many,
            output_dir=tmp_path / "p_unbounded",
            max_cells=5,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5)
    finally:
        policy.close()
    assert res.stop_reason == "finish_requested"
    assert res.stats["capacity_fast_retries"] == 8
    assert res.stats["timeout_or_other_retries"] == 0
    assert len(b_many.calls) == 9

    # 3. Unbounded capacity retries still stop cleanly with wall_budget_exhausted once
    #    exponential backoff exceeds remaining wall budget.
    robot_w = _FakeRobotToolkit(tmp_path / "r_cap_wall")
    policy_w = CodePolicyTools(
        robot_w,
        output_dir=tmp_path / "p_cap_wall",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b_cap_wall = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error=f"Selected model is at capacity ({i})",
                retryable=True,
                metadata={"retry_kind": "capacity_fast_retry"},
            )
            for i in range(10)
        ]
    )
    # Use small wall budget (2.0s) with base=0.5s, cap=1.5s, min_attempt=0.4s:
    # attempt 1 -> backoff ~0.5s (rem ~1.5 - 0.5 = 1.0 > 0.4, sleeps ~0.5s)
    # attempt 2 -> backoff ~1.0s (rem ~1.5 - 1.0 = 0.5 > 0.4 or <= 0.4),
    # eventually stops cleanly with wall_budget_exhausted well before attempt 10.
    try:
        res_w = StatelessCodeLoop(
            backend=b_cap_wall,
            output_dir=tmp_path / "p_cap_wall",
            max_cells=5,
            wall_timeout_s=1.8,
            min_attempt_budget_s=0.4,
            turn_retry_backoff_s=0.5,
            turn_retry_max_backoff_s=2.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy_w, max_turns=5)
    finally:
        policy_w.close()
    assert res_w.stop_reason == "wall_budget_exhausted"
    assert 1 <= len(b_cap_wall.calls) <= 3
    report_w = json.loads(
        (tmp_path / "p_cap_wall" / "stateless" / "report.json").read_text()
    )
    assert report_w["stop_reason"] == "wall_budget_exhausted"
    assert "insufficient episode wall budget" in (report_w["stop_detail"] or "")

    # 4. Ordinary timeout/transport retries remain capped at default 3.
    robot_t = _FakeRobotToolkit(tmp_path / "r_timeout_cap")
    policy_t = CodePolicyTools(
        robot_t,
        output_dir=tmp_path / "p_timeout_cap",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    b_timeout = _FakeBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error=f"stream disconnected ({i})",
                retryable=True,
                metadata={"retry_kind": "timeout_or_other"},
            )
            for i in range(6)
        ]
    )
    try:
        res_t = StatelessCodeLoop(
            backend=b_timeout,
            output_dir=tmp_path / "p_timeout_cap",
            max_cells=5,
            turn_retry_backoff_s=0.0,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy_t, max_turns=5)
    finally:
        policy_t.close()
    assert res_t.stop_reason == "host_error"
    assert len(b_timeout.calls) == 4
    report_t = json.loads(
        (tmp_path / "p_timeout_cap" / "stateless" / "report.json").read_text()
    )
    assert report_t["stop_detail"] == "transient_retries_exhausted"
    assert report_t["timeout_or_other_retries"] == 3


def test_stateless_loop_writes_input_image_paths_reasoning_and_usage_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot_obs")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "p_obs",
        exclude_tools=("observe",),
        finish_any_tool=True,
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)
    backend = _FakeBackend(
        [
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.1, 0.2, 0.3], succeed=True)",
                accepted_cell={"accepted": True, "cell_id": "cell_000001"},
                tool_call_id="tc_obs",
                input_tokens=1500,
                cached_input_tokens=800,
                output_tokens=90,
                reasoning_output_tokens=70,
                requests=1,
                metadata={
                    "thread_id": "th_obs",
                    "turn_id": "turn_obs",
                    "usage_observed": True,
                    "usage_detail": {"total": {"input_tokens": 1500}},
                    "reasoning": [{"id": "rs_1", "text": "Plan grasp approach"}],
                    "input_images": [
                        {
                            "label": "Current camera: front",
                            "camera": "front",
                            "path": "input-images/turn_0001_00_front.png",
                        },
                        {
                            "label": "Current camera: hand",
                            "camera": "hand",
                            "path": "input-images/turn_0001_01_hand.png",
                        },
                    ],
                },
            )
        ]
    )
    try:
        res = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "p_obs",
            max_cells=5,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5)
    finally:
        policy.close()

    assert res.stop_reason == "native_task_success"
    turn1 = json.loads(
        (tmp_path / "p_obs" / "stateless" / "turn_0001.json").read_text()
    )
    assert [img["path"] for img in turn1["images"]] == [
        "input-images/turn_0001_00_front.png",
        "input-images/turn_0001_01_hand.png",
    ]
    assert turn1["reasoning"] == [{"id": "rs_1", "text": "Plan grasp approach"}]
    assert turn1["thread_id"] == "th_obs"
    assert turn1["turn_id"] == "turn_obs"
    assert turn1["usage"]["usage_observed"] is True
    assert turn1["usage"]["detail"] == {"total": {"input_tokens": 1500}}


@pytest.mark.parametrize(
    (
        "stop_reason",
        "finish_result",
        "error",
        "expected_category",
        "expected_resolved_category",
        "expected_certain",
    ),
    [
        (
            "finish_requested",
            {"_finish": True, "status": "success", "stop_reason": "finish_requested"},
            None,
            "finish",
            "finish",
            True,
        ),
        (
            "native_task_success",
            {
                "_finish": True,
                "status": "success",
                "stop_reason": "native_task_success",
            },
            None,
            "finish",
            "finish",
            True,
        ),
        (
            "native_horizon_truncated",
            {
                "_finish": True,
                "status": "failure",
                "stop_reason": "native_horizon_truncated",
            },
            None,
            "budget",
            "budget",
            True,
        ),
        ("cell_budget", None, None, "budget", "budget", True),
        (
            "wall_budget_exhausted",
            None,
            "transient timeout on last retry",
            "timeout",
            "timeout",
            True,
        ),
        (
            "token_window_exceeded",
            None,
            "estimated input tokens exceeded",
            "budget",
            "error",
            True,
        ),
        ("model_returned_without_code", None, None, "completed", "completed", True),
        ("cancelled", None, None, "cancelled", "cancelled", True),
        ("host_error", None, "backend failed", "error", "error", True),
        (
            "execution_state_unknown",
            {
                "_finish": True,
                "status": "failure",
                "stop_reason": "execution_state_unknown",
            },
            None,
            "error",
            "error",
            False,
        ),
    ],
)
def test_stateless_stop_info_aligns_with_shared_stop_contracts(
    stop_reason: str,
    finish_result: dict[str, Any] | None,
    error: str | None,
    expected_category: str,
    expected_resolved_category: str,
    expected_certain: bool,
):
    from rpent.planner.base import PlannerResult, exploration_handoff
    from rpent.planner.stop import STOP_CATEGORIES, resolve_stop_info
    from rpent.stateless.loop import _build_stateless_stop_info

    info = _build_stateless_stop_info(
        stop_reason=stop_reason,
        finish_result=finish_result,
        error=error,
        execution_certain=True,
        cleanup_complete=True,
        process_interrupted=(stop_reason == "cancelled"),
    )
    assert info["reason"] == stop_reason
    assert info["category"] == expected_category
    assert info["category"] in STOP_CATEGORIES
    assert info["execution_certain"] is expected_certain
    assert info["cleanup_complete"] is True
    assert info["allow_new_session"] is False

    resolved = resolve_stop_info(
        info,
        reason=stop_reason,
        error=error,
        finish_result=finish_result,
    )
    assert resolved["reason"] == stop_reason
    assert resolved["category"] == expected_resolved_category
    assert (
        exploration_handoff(
            PlannerResult(
                finish_result=finish_result,
                error=error,
                stop_reason=stop_reason,
                stop_info=info,
            )
        )
        == "stop"
    )


def test_stateless_loop_populates_stop_info_and_marks_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _FakeRobotToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path / "policy",
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )

    def run_cell(code: str, cell_num: int) -> dict[str, Any]:
        policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3], "succeed": True})
        return {}

    _bind_inprocess_executor(policy, monkeypatch, run_cell)

    class _CloseFailingBackend(_FakeBackend):
        def close(self) -> None:
            raise RuntimeError("close failure")

    backend = _CloseFailingBackend(
        [
            BackendTurnResult(
                code="robo.move_pose(xyz=[0.1, 0.2, 0.3], succeed=True)",
                accepted_cell={"accepted": True, "cell_id": "cell_000001"},
                requests=1,
            )
        ]
    )
    try:
        res = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "p_stop_info",
            max_cells=5,
        ).solve(system_prompt="SYS", user_message="task", toolkit=policy, max_turns=5)
    finally:
        policy.close()

    assert res.stop_reason == "native_task_success"
    assert res.stop_info is not None
    assert res.stop_info["reason"] == "native_task_success"
    assert res.stop_info["category"] == "finish"
    assert res.stop_info["execution_certain"] is True
    assert res.stop_info["result_delivery_complete"] is True
    assert res.stop_info["cleanup_complete"] is False
    assert res.stop_info["allow_new_session"] is False

    report = json.loads(
        (tmp_path / "p_stop_info" / "stateless" / "report.json").read_text()
    )
    assert report["stop_info"] == res.stop_info
