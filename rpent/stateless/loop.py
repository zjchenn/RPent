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

"""Stateless code-policy execution loop aligned with XR3's submit-then-execute flow."""

from __future__ import annotations

import json
import math
import queue
import random
import threading
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort
from rpent.planner.base import Planner, PlannerResult
from rpent.planner.capabilities import InputTokenBudgetExceeded
from rpent.planner.stop import normalize_stop_info
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.stateless.contracts import (
    DEFAULT_CAPACITY_FAST_RETRIES,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MIN_ATTEMPT_BUDGET_S,
    DEFAULT_TURN_RETRIES,
    DEFAULT_TURN_RETRY_BACKOFF_S,
    DEFAULT_TURN_RETRY_MAX_BACKOFF_S,
    BackendTurnResult,
    StatelessBackend,
    StatelessLimits,
    TurnImage,
    check_input_budget,
    is_transient_turn_error,
)
from rpent.stateless.history import build_turn_context
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless")


def _format_camera_label(meta: Mapping[str, Any], index: int) -> str:
    camera = str(meta.get("camera") or f"camera_{index}")
    obs_id = meta.get("observation_id")
    width = meta.get("width")
    height = meta.get("height")
    if obs_id is not None and width is not None and height is not None:
        return (
            f"Current camera: {camera}; observation_id={obs_id}; "
            f"image_width={width}, image_height={height}; "
            "pixel_xy=[column,row] (zero-based)"
        )
    return f"Current camera: {camera}"


def _extract_observation(
    result: ToolResult, *, no_images: bool
) -> tuple[dict[str, Any], list[TurnImage]]:
    data = result.data if isinstance(result.data, Mapping) else {}
    if isinstance(data.get("state"), Mapping):
        obs_state = deepcopy(dict(data["state"]))
    else:
        obs_state = {
            key: deepcopy(value) for key, value in data.items() if key != "images"
        }

    images_meta = data.get("images")
    meta_list = images_meta if isinstance(images_meta, list) else []
    turn_images: list[TurnImage] = []
    if not no_images and result.images:
        for index, png_bytes in enumerate(result.images):
            meta = (
                dict(meta_list[index])
                if index < len(meta_list) and isinstance(meta_list[index], Mapping)
                else {}
            )
            label = _format_camera_label(meta, index)
            turn_images.append(TurnImage(label=label, png_bytes=png_bytes, meta=meta))
    return obs_state, turn_images


_STATELESS_STOP_CATEGORIES: dict[str, str] = {
    "finish": "finish",
    "finish_requested": "finish",
    "native_task_success": "finish",
    "cell_budget": "budget",
    "native_horizon_truncated": "budget",
    "step_budget": "budget",
    "token_window_exceeded": "budget",
    "wall_budget_exhausted": "timeout",
    "model_returned_without_code": "completed",
    "cancelled": "cancelled",
    "interrupted": "cancelled",
    "host_error": "error",
    "execution_state_unknown": "error",
}


def _build_stateless_stop_info(
    *,
    stop_reason: str | None,
    finish_result: Mapping[str, Any] | None,
    error: str | None,
    execution_certain: bool,
    cleanup_complete: bool,
    process_interrupted: bool,
) -> dict[str, Any]:
    """Build a #352-compatible ``stop_info`` payload preserving raw stateless reasons."""
    finish_accepted = (
        isinstance(finish_result, Mapping) and finish_result.get("_finish") is True
    )
    category: str | None = (
        _STATELESS_STOP_CATEGORIES.get(stop_reason) if stop_reason else None
    )
    if stop_reason == "model_returned_without_code" and error is not None:
        category = "error"
    elif category is None and finish_accepted and error is None:
        category = "finish"

    is_uncertain_state = stop_reason == "execution_state_unknown"
    effective_certain = bool(execution_certain and not is_uncertain_state)
    result_delivery_complete = (
        stop_reason not in {"host_error", "execution_state_unknown"}
        and not process_interrupted
    )
    raw: dict[str, Any] = {
        "execution_certain": effective_certain,
        "result_delivery_complete": result_delivery_complete,
        "cleanup_complete": bool(cleanup_complete),
        "allow_new_session": False,
        "process_interrupted": bool(process_interrupted),
    }
    if stop_reason:
        raw["reason"] = stop_reason
    if category is not None:
        raw["category"] = category
    return normalize_stop_info(
        raw,
        reason=stop_reason,
        error=error,
        finish_accepted=finish_accepted,
    )


def _classify_cell_stop_reason(
    cell_result: Mapping[str, Any],
    finish_result: Mapping[str, Any] | None,
) -> str:
    if finish_result is not None:
        return str(finish_result.get("stop_reason") or "finish_requested")
    if cell_result.get("timed_out"):
        return "python_timeout"
    if cell_result.get("interrupted"):
        return "worker_interrupted"
    if cell_result.get("act_call_limit_reached"):
        return "act_call_limit"
    if cell_result.get("exception") is not None:
        return "python_exception"
    return "cell_complete"


def _turn_image_records(
    turn_images: list[TurnImage],
    turn_result: BackendTurnResult | None = None,
) -> list[dict[str, Any]]:
    meta = turn_result.metadata if turn_result is not None else {}
    saved = meta.get("input_images") if isinstance(meta, Mapping) else None
    if isinstance(saved, list) and len(saved) == len(turn_images):
        return [dict(item) for item in saved if isinstance(item, Mapping)]
    return [{"label": img.label, **img.meta} for img in turn_images]


def _turn_observability_fields(
    turn_result: BackendTurnResult | None,
) -> dict[str, Any]:
    if turn_result is None or not isinstance(turn_result.metadata, Mapping):
        return {}
    meta = turn_result.metadata
    extra: dict[str, Any] = {}
    if meta.get("reasoning"):
        extra["reasoning"] = meta["reasoning"]
    if meta.get("thread_id"):
        extra["thread_id"] = meta["thread_id"]
    if meta.get("turn_id"):
        extra["turn_id"] = meta["turn_id"]
    return extra


class StatelessCodeLoop(Planner):
    """Run a robot-agnostic stateless submit-then-execute Python code loop.

    Each turn:
    1. Reads the latest state and images via the robot's host-only ``observe``
       tool (if registered).
    2. Builds ``[system, user]`` with ``single_copy_cells_and_acts.v1`` history
       and checks text budget (``utf8_bytes // 3 <= max_input_tokens``).
    3. Submits the turn to ``backend`` to obtain at most one validated
       ``python(code)`` cell without executing robot actions inside the turn.
    4. Executes the cell in ``CodePolicyTools``' persistent Python worker and
       projects its calls into the next turn's history.
    5. Stops on ``_finish``, ``cell_budget``, ``model_returned_without_code``,
       ``token_window_exceeded``, cancellation, or ``host_error``.
    """

    def __init__(
        self,
        *,
        backend: StatelessBackend,
        output_dir: str | Path,
        max_cells: int | None = DEFAULT_MAX_CELLS,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        turn_timeout_s: float | None = None,
        wall_timeout_s: float | None = None,
        min_attempt_budget_s: float | None = None,
        turn_retries: int = DEFAULT_TURN_RETRIES,
        capacity_fast_retries: int | None = DEFAULT_CAPACITY_FAST_RETRIES,
        turn_retry_backoff_s: float = DEFAULT_TURN_RETRY_BACKOFF_S,
        turn_retry_max_backoff_s: float | None = None,
        dashboard_events: DashboardEventSink | None = None,
        no_images: bool = False,
    ) -> None:
        if max_cells is not None and (type(max_cells) is not int or max_cells < 1):
            raise ValueError("max_cells must be a positive integer or None")
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")
        if wall_timeout_s is not None and (
            not math.isfinite(wall_timeout_s) or wall_timeout_s <= 0
        ):
            raise ValueError("wall_timeout_s must be finite and positive")
        if min_attempt_budget_s is not None and (
            not math.isfinite(min_attempt_budget_s) or min_attempt_budget_s < 0
        ):
            raise ValueError("min_attempt_budget_s must be finite and non-negative")
        if type(turn_retries) is not int or turn_retries < 0:
            raise ValueError("turn_retries must be a non-negative integer")
        if capacity_fast_retries is not None and (
            type(capacity_fast_retries) is not int or capacity_fast_retries < 0
        ):
            raise ValueError(
                "capacity_fast_retries must be a non-negative integer or None"
            )
        if not math.isfinite(turn_retry_backoff_s) or turn_retry_backoff_s < 0:
            raise ValueError("turn_retry_backoff_s must be finite and non-negative")
        if turn_retry_max_backoff_s is not None and (
            not math.isfinite(turn_retry_max_backoff_s) or turn_retry_max_backoff_s < 0
        ):
            raise ValueError("turn_retry_max_backoff_s must be finite and non-negative")
        self.backend = backend
        self.output_dir = Path(output_dir) / "stateless"
        self.max_cells = max_cells
        self.max_input_tokens = max_input_tokens
        self.turn_timeout_s = turn_timeout_s
        self.wall_timeout_s = (
            float(wall_timeout_s) if wall_timeout_s is not None else None
        )
        if self.wall_timeout_s is None:
            self._min_attempt_budget_s = 0.0
        elif min_attempt_budget_s is not None:
            self._min_attempt_budget_s = float(min_attempt_budget_s)
        else:
            self._min_attempt_budget_s = min(
                DEFAULT_MIN_ATTEMPT_BUDGET_S, self.wall_timeout_s * 0.1
            )
        self.turn_retries = turn_retries
        self.capacity_fast_retries = capacity_fast_retries
        self.turn_retry_backoff_s = float(turn_retry_backoff_s)
        self.turn_retry_max_backoff_s = (
            float(turn_retry_max_backoff_s)
            if turn_retry_max_backoff_s is not None
            else max(DEFAULT_TURN_RETRY_MAX_BACKOFF_S, self.turn_retry_backoff_s)
        )
        self.dashboard_events = dashboard_events or NullDashboardEventSink()
        self.no_images = no_images

    def _remaining_wall_s(self, started: float) -> float | None:
        if self.wall_timeout_s is None:
            return None
        return self.wall_timeout_s - (time.monotonic() - started)

    def _retry_backoff_seconds(self, retry_index: int = 0) -> float:
        if self.turn_retry_backoff_s <= 0:
            return 0.0
        exponent = max(0, retry_index)
        base_delay = self.turn_retry_backoff_s * (2**exponent)
        if self.turn_retry_max_backoff_s > 0:
            base_delay = min(base_delay, self.turn_retry_max_backoff_s)
        max_jitter = min(5.0, base_delay * 0.25)
        return base_delay + random.uniform(0.0, max_jitter)

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        if not isinstance(toolkit, CodePolicyTools):
            raise TypeError(
                "StatelessCodeLoop requires a CodePolicyTools toolkit "
                "(use --policy-mode code)"
            )
        if max_turns < 1:
            raise ValueError("max_turns must be positive")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        effective_max_cells = (
            self.max_cells if self.max_cells is not None else max_turns
        )
        limits = StatelessLimits(
            timeout_s=toolkit.timeout_s,
            max_act_calls=toolkit.max_calls,
            max_cells=effective_max_cells,
        )

        effective_system_prompt = adapt_stateless_system_prompt(
            system_prompt,
            transport=self.backend.transport_name,
            model=self.backend.model_name,
        )
        (self.output_dir / "system_prompt.txt").write_text(
            effective_system_prompt, encoding="utf-8"
        )

        attach_capture = getattr(self.backend, "attach_capture", None)
        if callable(attach_capture):
            try:
                capture_state = toolkit.state
            except RuntimeError:
                capture_state = None
            attach_capture(capture_state, uuid4().hex)

        stop_event = threading.Event()
        watcher_done = threading.Event()
        watcher_thread = self._start_interrupt_watcher(
            stop_event=stop_event,
            watcher_done=watcher_done,
            toolkit=toolkit,
            input_queue=input_queue,
            dashboard_interaction=dashboard_interaction,
        )

        started = time.monotonic()
        cell_records: list[dict[str, Any]] = []
        transcript_messages: list[dict[str, Any]] = []
        finish_result: dict[str, Any] | None = None
        stop_reason: str | None = None
        stop_detail: str | None = None
        error: str | None = None
        execution_certain = True
        process_interrupted = False
        cleanup_complete = True
        turns_used = 0
        cells_executed = 0
        total_tool_calls = 0
        total_input_tokens = 0
        total_cached_input_tokens = 0
        total_output_tokens = 0
        total_reasoning_output_tokens = 0
        total_requests = 0
        total_transient_retries = 0
        total_capacity_fast_retries = 0
        total_timeout_or_other_retries = 0

        try:
            for turn in range(1, effective_max_cells + 1):
                if stop_event.is_set():
                    stop_reason = "cancelled"
                    break

                remaining_wall = self._remaining_wall_s(started)
                if (
                    remaining_wall is not None
                    and remaining_wall <= self._min_attempt_budget_s
                ):
                    stop_reason = "wall_budget_exhausted"
                    stop_detail = (
                        f"episode wall budget {self.wall_timeout_s:g}s exhausted "
                        f"before turn {turn} (remaining={max(0.0, remaining_wall):.1f}s)"
                    )
                    logger.warning("Stateless loop stopping cleanly: %s", stop_detail)
                    break

                turn_started = time.monotonic()
                if toolkit.has_underlying_tool("observe"):
                    obs_result = toolkit.execute_host_tool("observe", {})
                    if stop_event.is_set() or (
                        isinstance(obs_result.data, Mapping)
                        and obs_result.data.get("code") == "tool_cancelled"
                    ):
                        stop_reason = "cancelled"
                        break
                    if obs_result.is_error:
                        stop_reason = "host_error"
                        error = f"observe failed: {obs_result.data.get('error')}"
                        break
                    if (
                        isinstance(obs_result.data, Mapping)
                        and obs_result.data.get("_finish") is True
                    ):
                        finish_result = dict(obs_result.data)
                        stop_reason = str(finish_result.get("stop_reason") or "finish")
                        break
                    obs_state, turn_images = _extract_observation(
                        obs_result, no_images=self.no_images
                    )
                else:
                    obs_state = {"task": user_message}
                    turn_images = []

                if stop_event.is_set():
                    stop_reason = "cancelled"
                    break

                context = build_turn_context(
                    state=obs_state,
                    limits=limits,
                    namespace_epoch=toolkit.namespace_epoch,
                    cell_records=cell_records,
                )
                user_text = json.dumps(
                    context,
                    ensure_ascii=(self.backend.transport_name == "api"),
                    allow_nan=False,
                )

                try:
                    estimated_tokens = check_input_budget(
                        self.max_input_tokens,
                        effective_system_prompt,
                        user_text,
                        *(img.label for img in turn_images),
                    )
                except InputTokenBudgetExceeded as exc:
                    stop_reason = "token_window_exceeded"
                    error = str(exc)
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": [
                                {"label": img.label, **img.meta} for img in turn_images
                            ],
                            "estimated_input_tokens": exc.estimated_tokens,
                            "max_input_tokens": exc.limit,
                            "code": None,
                            "usage": {},
                            "stop_reason": stop_reason,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if stop_event.is_set():
                    stop_reason = "cancelled"
                    break

                turn_attempts: list[dict[str, Any]] = []
                turn_retries_used = 0
                turn_capacity_retries_used = 0
                turn_other_retries_used = 0
                exhausted_detail: str | None = None
                wall_exhausted_detail: str | None = None
                turn_input_tokens = 0
                turn_cached_input_tokens = 0
                turn_output_tokens = 0
                turn_reasoning_output_tokens = 0
                turn_requests = 0
                turn_result = BackendTurnResult(
                    code=None, status="error", error="no submission attempt executed"
                )
                budget_exceeded: InputTokenBudgetExceeded | None = None

                attempt_index = 0
                while True:
                    attempt_index += 1
                    if stop_event.is_set():
                        turn_result = BackendTurnResult(
                            code=None,
                            status="cancelled",
                            error="cancelled",
                            elapsed_s=0.0,
                        )
                        break

                    attempt_timeout_s = self.turn_timeout_s
                    remaining_wall = self._remaining_wall_s(started)
                    if remaining_wall is not None:
                        if remaining_wall <= self._min_attempt_budget_s:
                            wall_exhausted_detail = (
                                f"episode wall budget {self.wall_timeout_s:g}s exhausted "
                                f"before turn {turn} attempt {attempt_index} "
                                f"(remaining={max(0.0, remaining_wall):.1f}s)"
                            )
                            logger.warning(
                                "Stateless turn %d stopping cleanly: %s",
                                turn,
                                wall_exhausted_detail,
                            )
                            break
                        attempt_timeout_s = (
                            remaining_wall
                            if attempt_timeout_s is None
                            else min(attempt_timeout_s, remaining_wall)
                        )

                    attempt_started = time.monotonic()
                    try:
                        turn_result = self.backend.submit_turn(
                            turn=turn,
                            next_cell_index=cells_executed + 1,
                            system_prompt=effective_system_prompt,
                            user_text=user_text,
                            images=turn_images,
                            timeout_s=attempt_timeout_s,
                        )
                    except InputTokenBudgetExceeded as exc:
                        budget_exceeded = exc
                        break

                    attempt_elapsed = round(
                        turn_result.elapsed_s or (time.monotonic() - attempt_started),
                        4,
                    )
                    turn_input_tokens += turn_result.input_tokens
                    turn_cached_input_tokens += turn_result.cached_input_tokens
                    turn_output_tokens += turn_result.output_tokens
                    turn_reasoning_output_tokens += turn_result.reasoning_output_tokens
                    turn_requests += turn_result.requests

                    is_retryable = (
                        turn_result.status == "error"
                        and not stop_event.is_set()
                        and is_transient_turn_error(turn_result)
                    )
                    meta = turn_result.metadata or {}
                    retry_kind = (
                        "capacity_fast_retry"
                        if meta.get("retry_kind") == "capacity_fast_retry"
                        else "timeout_or_other"
                    )
                    attempt_record: dict[str, Any] = {
                        "attempt": attempt_index,
                        "status": turn_result.status,
                        "retryable": is_retryable,
                        "retry_kind": retry_kind if is_retryable else None,
                        "error": turn_result.error,
                        "elapsed_s": attempt_elapsed,
                        "requests": turn_result.requests,
                        "backend_retries": int(meta.get("retries", 0)),
                    }
                    turn_attempts.append(attempt_record)

                    if not is_retryable:
                        break
                    if retry_kind == "capacity_fast_retry":
                        if (
                            self.capacity_fast_retries is not None
                            and turn_capacity_retries_used >= self.capacity_fast_retries
                        ):
                            exhausted_detail = "capacity_fast_retries_exhausted"
                            break
                        limit_for_kind: int | None = self.capacity_fast_retries
                        retry_index_for_kind = turn_capacity_retries_used
                    else:
                        if turn_other_retries_used >= self.turn_retries:
                            exhausted_detail = "transient_retries_exhausted"
                            break
                        limit_for_kind = self.turn_retries
                        retry_index_for_kind = turn_other_retries_used

                    backoff_s = self._retry_backoff_seconds(retry_index_for_kind)
                    remaining_after_attempt = self._remaining_wall_s(started)
                    if (
                        remaining_after_attempt is not None
                        and (remaining_after_attempt - backoff_s)
                        <= self._min_attempt_budget_s
                    ):
                        wall_exhausted_detail = (
                            f"insufficient episode wall budget for retry on turn {turn} "
                            f"(remaining={max(0.0, remaining_after_attempt):.1f}s, "
                            f"backoff={backoff_s:.1f}s, "
                            f"min_attempt={self._min_attempt_budget_s:.1f}s)"
                        )
                        logger.warning(
                            "Stateless turn %d stopping cleanly: %s",
                            turn,
                            wall_exhausted_detail,
                        )
                        break

                    if retry_kind == "capacity_fast_retry":
                        turn_capacity_retries_used += 1
                        total_capacity_fast_retries += 1
                        used_for_kind = turn_capacity_retries_used
                    else:
                        turn_other_retries_used += 1
                        total_timeout_or_other_retries += 1
                        used_for_kind = turn_other_retries_used

                    turn_retries_used += 1
                    total_transient_retries += 1
                    attempt_record["backoff_s"] = round(backoff_s, 3)
                    limit_label = (
                        "inf" if limit_for_kind is None else str(limit_for_kind)
                    )
                    logger.warning(
                        "Stateless turn %d transient failure (%s) on attempt %d (%s); "
                        "retrying in %.1fs (%d/%s %s retries)",
                        turn,
                        retry_kind,
                        attempt_index,
                        turn_result.error,
                        backoff_s,
                        used_for_kind,
                        limit_label,
                        retry_kind,
                    )
                    if backoff_s > 0 and stop_event.wait(backoff_s):
                        turn_result = BackendTurnResult(
                            code=None,
                            status="cancelled",
                            error="cancelled",
                            elapsed_s=0.0,
                        )
                        break

                if budget_exceeded is not None:
                    stop_reason = "token_window_exceeded"
                    error = str(budget_exceeded)
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": [
                                {"label": img.label, **img.meta} for img in turn_images
                            ],
                            "estimated_input_tokens": budget_exceeded.estimated_tokens,
                            "max_input_tokens": budget_exceeded.limit,
                            "code": None,
                            "usage": {},
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                turns_used += 1
                total_input_tokens += turn_input_tokens
                total_cached_input_tokens += turn_cached_input_tokens
                total_output_tokens += turn_output_tokens
                total_reasoning_output_tokens += turn_reasoning_output_tokens
                total_requests += turn_requests

                result_meta = (
                    turn_result.metadata
                    if isinstance(turn_result.metadata, Mapping)
                    else {}
                )
                usage_observed = bool(
                    result_meta.get("usage_observed")
                    or turn_requests > 0
                    or turn_input_tokens > 0
                    or turn_output_tokens > 0
                )
                turn_usage: dict[str, Any] = {
                    "input_tokens": turn_input_tokens,
                    "cached_input_tokens": turn_cached_input_tokens,
                    "output_tokens": turn_output_tokens,
                    "reasoning_output_tokens": turn_reasoning_output_tokens,
                    "requests": turn_requests,
                    "estimated_input_tokens": estimated_tokens,
                    "usage_observed": usage_observed,
                }
                if result_meta.get("usage_detail"):
                    turn_usage["detail"] = result_meta["usage_detail"]
                turn_image_records = _turn_image_records(turn_images, turn_result)
                observability_fields = _turn_observability_fields(turn_result)
                self.dashboard_events.emit(
                    UsageEvent(
                        inp=total_input_tokens,
                        out=total_output_tokens,
                        tool_calls=total_tool_calls,
                    )
                )

                if turn_result.status == "cancelled" or stop_event.is_set():
                    stop_reason = "cancelled"
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "error": turn_result.error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if wall_exhausted_detail is not None:
                    stop_reason = "wall_budget_exhausted"
                    stop_detail = wall_exhausted_detail
                    error = (
                        turn_result.error
                        if turn_result.status == "error" and turn_attempts
                        else None
                    )
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if turn_result.status == "error":
                    stop_reason = "host_error"
                    if exhausted_detail is not None:
                        stop_detail = exhausted_detail
                    error = turn_result.error or "backend submission failed"
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if turn_result.code is None:
                    stop_reason = "model_returned_without_code"
                    stop_detail = turn_result.error
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "assistant_text": turn_result.assistant_text,
                            "stop_reason": stop_reason,
                            "error": turn_result.error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                code = turn_result.code
                self.dashboard_events.emit(
                    TranscriptEvent(
                        {"type": "tool_call", "tool": "python", "args": {"code": code}}
                    )
                )

                exec_started = time.monotonic()
                exec_result = toolkit.execute_tool("python", {"code": code})
                exec_elapsed = time.monotonic() - exec_started
                execution_certain = not bool(
                    getattr(exec_result, "execution_uncertain", False)
                )

                if (
                    isinstance(exec_result.data, Mapping)
                    and exec_result.data.get("code") == "tool_cancelled"
                ):
                    stop_reason = "cancelled"
                    process_interrupted = True
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": code,
                            "accepted_cell": turn_result.accepted_cell,
                            "tool_call_id": turn_result.tool_call_id,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_elapsed_s": round(turn_result.elapsed_s, 4),
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "execution": None,
                            "stop_reason": stop_reason,
                            "error": exec_result.data.get("error"),
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                cell_meta = toolkit.last_cell_result or dict(exec_result.data)
                cell_calls = toolkit.last_cell_calls
                verdict = toolkit.finish_result
                if (
                    verdict is None
                    and exec_result.data.get("_finish") is True
                    and not exec_result.is_error
                ):
                    verdict = dict(exec_result.data)

                cells_executed += 1
                total_tool_calls += len(cell_calls)
                cell_id = (turn_result.accepted_cell or {}).get(
                    "cell_id"
                ) or f"cell_{cell_meta.get('cell', cells_executed):06d}"
                cell_stop = _classify_cell_stop_reason(cell_meta, verdict)

                cell_record = {
                    "cell_id": cell_id,
                    "cell": int(cell_meta.get("cell", cells_executed)),
                    "planner_turn": turn,
                    "code": code,
                    "exception": cell_meta.get("exception"),
                    "interrupted": bool(cell_meta.get("interrupted", False)),
                    "timed_out": bool(cell_meta.get("timed_out", False)),
                    "namespace_reset": bool(cell_meta.get("namespace_reset", False)),
                    "stop_reason": cell_stop,
                    "primitive_call_count": len(cell_calls),
                    "elapsed_s": round(
                        float(cell_meta.get("elapsed_s", exec_elapsed)), 4
                    ),
                    "calls": cell_calls,
                }
                cell_records.append(cell_record)

                cell_summary_for_ui = {
                    "cell_id": cell_id,
                    "stop_reason": cell_stop,
                    "primitive_call_count": len(cell_calls),
                    "exception": cell_meta.get("exception"),
                    "finished": verdict is not None,
                }
                self.dashboard_events.emit(
                    TranscriptEvent(
                        {
                            "type": "tool_result",
                            "tool": "python",
                            "result": cell_summary_for_ui,
                        }
                    )
                )
                self.dashboard_events.emit(
                    UsageEvent(
                        inp=total_input_tokens,
                        out=total_output_tokens,
                        tool_calls=total_tool_calls,
                    )
                )

                transcript_messages.append(
                    {
                        "role": "assistant",
                        "turn": turn,
                        "tool": "python",
                        "tool_call_id": turn_result.tool_call_id,
                        "code": code,
                        "cell_result": cell_summary_for_ui,
                    }
                )

                self._write_turn_artifact(
                    turn=turn,
                    payload={
                        "planner_turn": turn,
                        "request_text": user_text,
                        "images": turn_image_records,
                        "code": code,
                        "accepted_cell": turn_result.accepted_cell,
                        "tool_call_id": turn_result.tool_call_id,
                        "usage": turn_usage,
                        **observability_fields,
                        "submission_elapsed_s": round(turn_result.elapsed_s, 4),
                        "submission_attempts": list(turn_result.submission_attempts),
                        "transient_retries": turn_retries_used,
                        "capacity_fast_retries": turn_capacity_retries_used,
                        "timeout_or_other_retries": turn_other_retries_used,
                        "turn_attempts": turn_attempts,
                        "execution": {
                            "cell_id": cell_id,
                            "stop_reason": cell_stop,
                            "primitive_call_count": len(cell_calls),
                            "exception": cell_meta.get("exception"),
                            "interrupted": cell_record["interrupted"],
                            "timed_out": cell_record["timed_out"],
                            "namespace_reset": cell_record["namespace_reset"],
                            "elapsed_s": cell_record["elapsed_s"],
                        },
                        "elapsed_s": round(time.monotonic() - turn_started, 4),
                    },
                )

                if verdict is not None:
                    finish_result = verdict
                    stop_reason = str(verdict.get("stop_reason") or "finish")
                    break
                if exec_result.data.get("code") == "tool_cancelled":
                    stop_reason = "cancelled"
                    process_interrupted = True
                    if cell_record["interrupted"]:
                        execution_certain = False
                    break
                if cells_executed >= effective_max_cells:
                    stop_reason = "cell_budget"
                    break
            else:
                if stop_reason is None:
                    stop_reason = "cell_budget"
        except KeyboardInterrupt:
            stop_reason = "cancelled"
            process_interrupted = True
            raise
        except Exception as exc:
            stop_reason = "host_error"
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("Stateless code loop failed")
        finally:
            watcher_done.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
            try:
                self.backend.close()
            except Exception:
                cleanup_complete = False
                logger.exception("Failed to close stateless backend")

            if stop_reason == "cancelled":
                process_interrupted = True
            stop_info = _build_stateless_stop_info(
                stop_reason=stop_reason,
                finish_result=finish_result,
                error=error,
                execution_certain=execution_certain,
                cleanup_complete=cleanup_complete,
                process_interrupted=process_interrupted,
            )

            elapsed_total = round(time.monotonic() - started, 4)
            report = {
                "stop_reason": stop_reason,
                "stop_info": stop_info,
                "stop_detail": stop_detail,
                "cells": cells_executed,
                "turns": turns_used,
                "calls": total_tool_calls,
                "tokens": {
                    "input": total_input_tokens,
                    "cached_input": total_cached_input_tokens,
                    "output": total_output_tokens,
                    "reasoning_output": total_reasoning_output_tokens,
                },
                "requests": total_requests,
                "transient_retries": total_transient_retries,
                "capacity_fast_retries": total_capacity_fast_retries,
                "timeout_or_other_retries": total_timeout_or_other_retries,
                "wall_timeout_s": self.wall_timeout_s,
                "elapsed_s": elapsed_total,
                "finish_result": finish_result,
                "error": error,
                "backend": self.backend.transport_name,
                "model": self.backend.model_name,
            }
            (self.output_dir / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

        stats = {
            "total_input_tokens": total_input_tokens,
            "total_cached_input_tokens": total_cached_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_reasoning_output_tokens": total_reasoning_output_tokens,
            "turns_used": turns_used,
            "cells_executed": cells_executed,
            "tool_calls": total_tool_calls,
            "requests": total_requests,
            "transient_retries": total_transient_retries,
            "capacity_fast_retries": total_capacity_fast_retries,
            "timeout_or_other_retries": total_timeout_or_other_retries,
            "stop_reason": stop_reason,
        }
        return PlannerResult(
            finish_result=finish_result,
            messages=transcript_messages,
            stats=stats,
            error=error,
            stop_reason=stop_reason,
            stop_info=stop_info,
        )

    def _write_turn_artifact(self, *, turn: int, payload: dict[str, Any]) -> None:
        path = self.output_dir / f"turn_{turn:04d}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def _start_interrupt_watcher(
        self,
        *,
        stop_event: threading.Event,
        watcher_done: threading.Event,
        toolkit: CodePolicyTools,
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
    ) -> threading.Thread | None:
        if input_queue is None and dashboard_interaction is None:
            return None

        def _watch() -> None:
            while not watcher_done.wait(0.1):
                if input_queue is not None:
                    try:
                        item = input_queue.get_nowait()
                    except queue.Empty:
                        item = "keep_going"
                    if item is None:
                        stop_event.set()
                        self.backend.cancel()
                        toolkit.cancel_active_and_wait()
                        return
                if dashboard_interaction is not None:
                    if getattr(
                        dashboard_interaction, "task_replacement_requested", False
                    ) or getattr(
                        dashboard_interaction, "task_finalization_cancelled", False
                    ):
                        stop_event.set()
                        self.backend.cancel()
                        toolkit.cancel_active_and_wait()
                        return

        thread = threading.Thread(
            target=_watch, name="stateless-interrupt-watcher", daemon=True
        )
        thread.start()
        return thread
