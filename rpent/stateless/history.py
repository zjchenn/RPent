# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-copy history projection (``single_copy_cells_and_acts.v1``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from rpent.stateless.contracts import StatelessLimits
from rpent.stateless.map_input import MAP_INPUT_POLICY, project_state_map

HISTORY_INPUT_POLICY = "single_copy_cells_and_acts.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"

HISTORY_INPUT_GUIDANCE = (
    "Full-feedback history is stored once: session_history contains prior Python "
    "source and cell outcomes; state.step_feedback contains all prior ACT attempts "
    "and full receipts. Each cell's act_range=[start,end] selects its zero-based, "
    "end-exclusive slice in step_feedback. The final entry is the latest cell. "
    "There is no additional cell_feedback or last_tool_result copy. Raw execution "
    "archives retain their original complete structure."
)

BUDGET_SCOPE_NOTE = (
    "ACT-call and execution-time limits reset for every cell; task cells do not "
    "reset. Continue while task budget remains and native success is false."
)

_BULKY_RESULT_KEYS = frozenset(
    {
        "images",
        "image",
        "_image_bytes",
        "_image_wrist_bytes",
        "robot",
        "observation_refs",
        "semantic_map",
        "semantic_refresh_s",
    }
)

_CELL_HISTORY_STRIPPED_KEYS = frozenset(
    {"last_tool_result", "stdout", "stderr", "calls", "state"}
)


def _strip_bulky_fields(value: Any) -> Any:
    if isinstance(value, dict):
        if len(value) == 1 and "__ndarray__" in value:
            spec = value["__ndarray__"]
            if isinstance(spec, dict):
                return {
                    "__ndarray__": {
                        "dtype": spec.get("dtype"),
                        "shape": spec.get("shape"),
                    }
                }
        return {
            key: _strip_bulky_fields(item)
            for key, item in value.items()
            if key not in _BULKY_RESULT_KEYS
        }
    if isinstance(value, list):
        return [_strip_bulky_fields(item) for item in value]
    return deepcopy(value)


def project_call_result(call: Mapping[str, Any]) -> dict[str, Any]:
    """Project one raw ``robo.*`` call record into a ``step_feedback`` entry.

    If the tool returned ``{"result", "state"}``, keep only ``result`` (dropping
    the repeated environment snapshot and any nested ``robot`` snapshot).
    Otherwise keep the payload stripped of bulky image/snapshot fields.
    """
    tool_name = call.get("tool")
    arguments = call.get("arguments")
    act: dict[str, Any] = {"primitive": tool_name}
    if isinstance(arguments, Mapping):
        for key, value in arguments.items():
            if key != "primitive":
                act[key] = deepcopy(value)

    if "result" in call:
        raw = call["result"]
        if isinstance(raw, Mapping) and "result" in raw and "state" in raw:
            projected_result = deepcopy(raw["result"])
            if isinstance(projected_result, dict):
                projected_result.pop("robot", None)
                projected_result.pop("semantic_map", None)
                projected_result.pop("semantic_refresh_s", None)
        elif isinstance(raw, Mapping):
            projected_result = _strip_bulky_fields(raw)
        else:
            projected_result = deepcopy(raw)
        if (
            "error" in call
            and isinstance(projected_result, dict)
            and "error" not in projected_result
        ):
            projected_result["error"] = call["error"]
    elif "error" in call:
        projected_result = {"error": call["error"]}
    else:
        projected_result = {}

    return {"act": act, "result": projected_result}


def project_step_feedback(
    cell_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten all prior cell ``robo.*`` calls into a single deduplicated list."""
    feedback: list[dict[str, Any]] = []
    for record in cell_records:
        calls = record.get("calls") or ()
        for call in calls:
            feedback.append(project_call_result(call))
    return feedback


def project_history(context: Mapping[str, Any]) -> dict[str, Any]:
    """Deduplicate full-feedback presentation without mutating raw evidence.

    Guarantees:
    - Each cell's Python source appears once in ``session_history``.
    - Each primitive call's receipt appears once in ``state.step_feedback``.
    - Every cell entry carries a 0-based, end-exclusive ``act_range = [s, e]``
      whose total coverage matches ``len(state.step_feedback)``.
    - ``stdout``, ``stderr``, ``last_tool_result``, and ``cell_feedback`` are
      excluded from model input.
    """
    result = deepcopy(dict(context))
    policy = result.get("history_policy")
    if policy is not None:
        if policy != HISTORY_INPUT_POLICY:
            raise ValueError(f"unknown history input policy: {policy!r}")
        return result

    cells = result.get("session_history")
    state = result.get("state")
    acts = state.get("step_feedback") if isinstance(state, dict) else None
    if not isinstance(cells, list) or not isinstance(acts, list):
        return result

    offset = 0
    counted = all("primitive_call_count" in cell for cell in cells)
    for cell in cells:
        count = cell.get("tool_call_count", cell.get("primitive_call_count", 0))
        if type(count) is not int or count < 0:
            raise ValueError("invalid history primitive call count")
        if counted:
            cell["act_range"] = [offset, offset + count]
        offset += count
        for forbidden in _CELL_HISTORY_STRIPPED_KEYS:
            cell.pop(forbidden, None)

    if counted and offset != len(acts):
        raise ValueError("cell history does not cover exactly the prior ACT receipts")

    result.pop("cell_feedback", None)
    result["history_policy"] = HISTORY_INPUT_POLICY
    return result


def build_turn_context(
    *,
    state: Mapping[str, Any],
    limits: StatelessLimits,
    namespace_epoch: int,
    cell_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble and project the per-turn JSON context sent in the user message."""
    state_copy = project_state_map(state)
    state_copy["step_feedback"] = project_step_feedback(cell_records)

    cells_executed = len(cell_records)
    session_history: list[dict[str, Any]] = []
    for record in cell_records:
        session_history.append(
            {
                "cell_id": record["cell_id"],
                "cell": record["cell"],
                "planner_turn": record["planner_turn"],
                "code": record["code"],
                "exception": deepcopy(record.get("exception")),
                "interrupted": bool(record.get("interrupted", False)),
                "timed_out": bool(record.get("timed_out", False)),
                "namespace_reset": bool(record.get("namespace_reset", False)),
                "stop_reason": record.get("stop_reason", "cell_complete"),
                "primitive_call_count": int(record.get("primitive_call_count", 0)),
                "elapsed_s": round(float(record.get("elapsed_s", 0.0)), 4),
            }
        )

    context: dict[str, Any] = {
        "state": state_copy,
        "limits": limits.to_dict(),
        "namespace_epoch": namespace_epoch,
        "feedback_policy": FEEDBACK_POLICY,
        "map_policy": MAP_INPUT_POLICY,
        "budget": {
            "task_cells_limit": limits.max_cells,
            "task_cells_executed": cells_executed,
            "task_cells_remaining": max(0, limits.max_cells - cells_executed),
            "act_calls_per_cell_limit": limits.max_act_calls,
            "execution_seconds_per_cell": float(limits.timeout_s),
            "scope": BUDGET_SCOPE_NOTE,
        },
        "session_history": session_history,
    }
    return project_history(context)
