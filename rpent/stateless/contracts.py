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

"""Contracts, validation, submission gate, and budgets for stateless code policy."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.planner.capabilities import InputTokenBudgetExceeded

PYTHON_TOOL_NAME = "python"
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_MAX_CELLS = 120
DEFAULT_MAX_DATA_BYTES = 256 * 1024 * 1024
DEFAULT_STATELESS_CODE_TIMEOUT_S = 600.0
DEFAULT_STATELESS_CODE_MAX_CALLS = 32
DEFAULT_MAX_SUBMISSION_RETRIES = 3
DEFAULT_TURN_RETRIES = 3
DEFAULT_CAPACITY_FAST_RETRIES: int | None = None
DEFAULT_TURN_RETRY_BACKOFF_S = 30.0
DEFAULT_TURN_RETRY_MAX_BACKOFF_S = 240.0
DEFAULT_MIN_ATTEMPT_BUDGET_S = 30.0
DEFAULT_CODEX_STREAM_MAX_RETRIES = 0
DEFAULT_CODEX_REQUEST_MAX_RETRIES = 0
DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S = 0.8
CAPACITY_FAST_RETRY_PATTERNS: tuple[str, ...] = ("at capacity",)

PYTHON_TOOL_DESCRIPTION = (
    "Submit exactly one complete Python cell. This only validates and queues "
    "code; accepted is NOT an execution result. The host ends this model turn, "
    "then executes the cell. Results and current images arrive in the next "
    "decision. Do not resubmit accepted code."
)

PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_SOURCE_BYTES,
        }
    },
    "required": ["code"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class StatelessLimits:
    """Task-level and per-cell execution limits reported in every turn's JSON input."""

    timeout_s: float = DEFAULT_STATELESS_CODE_TIMEOUT_S
    max_act_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS
    max_cells: int = DEFAULT_MAX_CELLS
    max_data_bytes: int = DEFAULT_MAX_DATA_BYTES

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if type(self.max_act_calls) is not int or self.max_act_calls <= 0:
            raise ValueError("max_act_calls must be a positive integer")
        if type(self.max_cells) is not int or self.max_cells <= 0:
            raise ValueError("max_cells must be a positive integer")
        if type(self.max_data_bytes) is not int or self.max_data_bytes <= 0:
            raise ValueError("max_data_bytes must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_s": float(self.timeout_s),
            "max_act_calls": self.max_act_calls,
            "max_cells": self.max_cells,
            "max_data_bytes": self.max_data_bytes,
        }


def estimate_text_tokens(*text_parts: str) -> int:
    """Estimate text input tokens using XR3's ``sum(utf8_bytes) // 3`` rule."""
    return sum(len(part.encode("utf-8")) for part in text_parts if part) // 3


def check_input_budget(max_input_tokens: int, *text_parts: str) -> int:
    """Fail closed when estimated text input tokens exceed ``max_input_tokens``."""
    if type(max_input_tokens) is not int or max_input_tokens < 1:
        raise ValueError("max_input_tokens must be a positive integer")
    estimated = estimate_text_tokens(*text_parts)
    if estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated


def validate_program(value: Any) -> str:
    """Validate one ``python(code=...)`` submission payload without executing it.

    Checks:
    1. ``value`` is a dict with strictly one key ``"code"`` (no extra fields).
    2. ``code`` is a non-empty ``str`` whose UTF-8 encoding is at most 64 KiB.
    3. ``compile(code, "<python_cell>", "exec")`` succeeds cleanly.
    """
    if not isinstance(value, dict):
        raise ValueError("python tool arguments must be a JSON object")
    keys = set(value.keys())
    if "code" not in keys:
        raise ValueError("missing required field: code")
    extra = sorted(keys - {"code"})
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(extra)}")
    code = value["code"]
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if len(code) < 1:
        raise ValueError("code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be no larger than 64 KiB")
    compile(code, "<python_cell>", "exec")
    return code


class CodeSubmission:
    """Thread-safe single-cell validator and acceptance gate for one model turn."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self._output_dir = Path(output_dir) if output_dir is not None else None
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._open = False
        self._turn = 0
        self._next_cell_index = 1
        self.value: dict[str, Any] | None = None
        self.accepted: dict[str, Any] | None = None
        self.attempts: list[dict[str, Any]] = []

    def begin(self, *, turn: int, next_cell_index: int) -> None:
        with self._lock:
            self._open = True
            self._turn = turn
            self._next_cell_index = next_cell_index
            self.value = None
            self.accepted = None
            self.attempts = []

    def close(self) -> None:
        with self._lock:
            self._open = False

    def submit(self, name: str, value: Any) -> dict[str, Any]:
        """Validate and accept at most one ``python(code=...)`` cell for this turn."""
        with self._lock:
            if name != PYTHON_TOOL_NAME or not self._open or self.accepted is not None:
                return {
                    "accepted": False,
                    "error": "submission closed; only one cell may be accepted per decision",
                    "motion_attempted": False,
                }
            try:
                code = validate_program(value)
            except (ValueError, TypeError, SyntaxError) as exc:
                receipt = {
                    "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "motion_attempted": False,
                }
                self.attempts.append(
                    {"arguments": deepcopy(value), "result": deepcopy(receipt)}
                )
                return receipt

            cell_id = f"cell_{self._next_cell_index:06d}"
            accepted = {
                "accepted": True,
                "cell_id": cell_id,
                "planner_turn": self._turn,
                "motion_attempted": False,
                "execution": "pending_host_execution",
            }
            if self._output_dir is not None:
                (self._output_dir / f"turn_{self._turn:04d}.py").write_text(
                    code, encoding="utf-8"
                )
                (self._output_dir / f"turn_{self._turn:04d}.json").write_text(
                    json.dumps(
                        {"arguments": value, "receipt": accepted},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self.value = deepcopy(value)
            self.accepted = accepted
            self._open = False
            return deepcopy(accepted)


@dataclass(frozen=True)
class TurnImage:
    """One labeled camera image sent to the model on a stateless turn."""

    label: str
    png_bytes: bytes
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendTurnResult:
    """Structured outcome of a single stateless model submission turn."""

    code: str | None
    accepted_cell: dict[str, Any] | None = None
    tool_call_id: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    submission_attempts: tuple[dict[str, Any], ...] = ()
    status: str = "completed"
    error: str | None = None
    retryable: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


_TRANSIENT_ERROR_TOKENS = (
    "at capacity",
    "stream disconnected",
    "response_stream_disconnected",
    "reconnecting",
    "rate limit",
    "rate_limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "overloaded",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "serveroverloaded",
    "server_overloaded",
    "stream disconnected",
    "stream closed before",
    "response_stream_disconnected",
    "http_connection_failed",
    "workspace routing",
    "reconnecting",
    "connection reset",
    "connection closed",
    "connection aborted",
    "broken pipe",
    "timed out",
    "timeout",
    "429",
    "500",
    "502",
    "503",
    "504",
)

_NON_RETRYABLE_ERROR_TOKENS = (
    "lacked confirmed terminal state",
    "post-accept interrupt timed out",
    "ended with unexpected status",
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "invalid_api_key",
)


def is_transient_error_text(text: str | None) -> bool:
    """Return True if an error message indicates a transient transport/capacity fault."""
    if not text:
        return False
    lower = text.lower()
    if any(token in lower for token in _NON_RETRYABLE_ERROR_TOKENS):
        return False
    return any(token in lower for token in _TRANSIENT_ERROR_TOKENS)


def _extract_error_strings(value: Any, *, depth: int = 0) -> list[str]:
    if value is None or depth > 4:
        return []
    if isinstance(value, str):
        return [value]
    out: list[str] = []
    if isinstance(value, dict):
        for key in ("additional_details", "message", "error", "detail", "details"):
            if key in value:
                out.extend(_extract_error_strings(value[key], depth=depth + 1))
        return out
    for attr in ("additional_details", "message", "error", "detail", "details"):
        if hasattr(value, attr):
            out.extend(_extract_error_strings(getattr(value, attr), depth=depth + 1))
    return out


def is_capacity_retry_error(
    payload_or_text: Any,
    *,
    patterns: Sequence[str] = CAPACITY_FAST_RETRY_PATTERNS,
) -> bool:
    """Return True when a Codex retry payload matches a capacity-throttling pattern."""
    if not patterns:
        return False
    parts = _extract_error_strings(payload_or_text)
    if not parts and payload_or_text is not None:
        parts = [str(payload_or_text)]
    combined = " ".join(parts).lower()
    return any(pattern.lower() in combined for pattern in patterns if pattern)


def is_transient_turn_error(result: BackendTurnResult) -> bool:
    """Classify whether a failed ``BackendTurnResult`` is safe to retry for the same turn."""
    if result.status != "error":
        return False
    if result.accepted_cell is not None or result.code is not None:
        return False
    meta = result.metadata or {}
    if meta.get("non_retryable"):
        return False
    if result.retryable:
        return True
    return is_transient_error_text(result.error)


class StatelessBackend(Protocol):
    """Protocol implemented by model transports driving ``StatelessCodeLoop``."""

    transport_name: str
    model_name: str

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
        """Run one fresh model turn and return at most one validated Python cell."""
        ...

    def cancel(self) -> None:
        """Cancel an in-flight model submission turn, if any."""
        ...

    def close(self) -> None:
        """Release any persistent client or transport resources."""
        ...
