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

"""XR3 five-primitive Toolkit surface for LIBERO.

Registers ONLY:
- ``robo.*`` primitives: ``move_pose``, ``move_delta``, ``set_gripper``, ``ground``, ``finish``
- ``data.*`` tools: ``data_state``, ``data_read``
- host-only observation tool: ``observe``
"""

from __future__ import annotations

import math
import threading
import time
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from robots.libero import tools as libero_tools
from robots.libero.toolkit import _capture_libero_call
from robots.libero.xr3.motion import (
    MAX_DELTA_NORM_M,
    move_delta_xr3,
    move_pose_xr3,
    move_to_xr3,
    pitch_of_quat,
    resolve_gripper_cmd,
    set_gripper_xr3,
    wrap_angle,
    yaw_of_quat,
)
from robots.libero.xr3.observation import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_DATA_BYTES,
    STATE_SCHEMA,
    MolmoSurfaceGrounding,
    ObservationRefs,
    PixelGrounding,
    Xr3Observation,
    Xr3ObservationCache,
)
from robots.libero.xr3.semantic_map import SemanticMap
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, Toolkit
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("libero_xr3_toolkit")

XR3_ACT_TOOLS = frozenset(
    {"move_pose", "move_delta", "set_gripper", "ground", "finish"}
)
XR3_AVAILABLE_PRIMITIVES = [
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
]

Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Quat4 = Annotated[list[float], Field(min_length=4, max_length=4)]
PixelXY = Annotated[list[int], Field(min_length=2, max_length=2)]
CameraName = Literal["agentview", "wrist"]
GripCommand = float | Literal["hold"]
ExplanationText = Annotated[str, Field(min_length=1, max_length=800)]


class PixelTarget(BaseModel):
    """Pixel-selected visible surface target in the current 512x512 camera image."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pixel_xy: PixelXY = Field(
        description="Selected [column, row] pixel in the current 512x512 camera image; origin top-left."
    )
    observation_id: Annotated[str, Field(min_length=1)] = Field(
        description="ID of the current observation used to select this pixel."
    )
    camera: CameraName = "agentview"
    offset_xyz: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class MolmoTarget(BaseModel):
    """Molmo-grounded visible surface target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    query: Annotated[str, Field(min_length=1)] = Field(
        description="Precise visual description of the visible target surface point."
    )
    camera: CameraName = "agentview"
    offset_xyz: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class Xr3LiberoToolkit(Toolkit):
    """LIBERO toolkit exposing the XR3 five-primitive surface + data.* + observe."""

    # XR3 motion tools capture their own 512x512 boundary observations and
    # return structured {"result": ..., "state": ...} receipts directly.
    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None = None,
        pointing_mode: Literal["pixel", "molmo"] = "pixel",
        image_size: int = DEFAULT_IMAGE_SIZE,
        max_data_bytes: int = DEFAULT_MAX_DATA_BYTES,
        state_output_dir: Path | str | None = None,
        mode: str = "evaluation",
    ) -> None:
        if mode != "evaluation":
            raise ValueError(
                f"XR3 LIBERO surface supports evaluation only, got mode={mode!r}"
            )
        if pointing_mode not in {"pixel", "molmo"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and runtime_kwargs.get("molmo_client") is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")

        self._pointing_mode: Literal["pixel", "molmo"] = pointing_mode
        self._state_output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(self._state_output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=None,
            action_model_available=False,
        )
        del memory  # XR3 mode runs without RPent task memory.

        self._state_lock = threading.RLock()
        self._solved = False
        self._actions_executed = 0
        self._control_steps = 0
        self._stop_reason: str | None = None
        self._task_language: str = ""
        self._refs = ObservationRefs(max_bytes=max_data_bytes)
        self._last_observed_id: str | None = None
        self._acts_since_observe = False
        self._semantic_map: SemanticMap | None = None
        self._map_error: str | None = None

        self._init_primitives(runtime_kwargs=runtime_kwargs, image_size=image_size)
        self._register_xr3_tools()

    # ------------------------------------------------------------------
    # Initialization & registration
    # ------------------------------------------------------------------

    def _register_common_tools(self) -> None:
        # XR3 surface registers its own exact 8-tool contract in _register_xr3_tools.
        return

    def _init_primitives(
        self, *, runtime_kwargs: dict[str, Any], image_size: int
    ) -> None:
        self._state.reset()
        kwargs = dict(runtime_kwargs)
        molmo_client = kwargs.pop("molmo_client", None)
        semantic_map_frontend = kwargs.pop("semantic_map_frontend", None)
        semantic_map = kwargs.pop("semantic_map", None)
        kwargs.pop("geometry_grounder", None)
        kwargs.pop("model", None)
        kwargs.pop("sam3_client", None)
        env = kwargs["env"]
        wrapped_env = CapturingEnvClient(
            env,
            self._state,
            capture_call=partial(_capture_libero_call, env),
        )
        self._primitives = libero_tools.LiberoPrimitives(
            env=wrapped_env,
            model=None,
            sam3_client=None,
            check_cancelled=self.raise_if_cancelled,
            molmo_client=molmo_client,
            policy_kind=None,
        )
        self._primitives.reset()
        self._primitives.start_recording()
        if hasattr(self._primitives.env, "get_task_language"):
            self._task_language = str(self._primitives.env.get_task_language() or "")
        self._observations = Xr3ObservationCache(
            self._primitives.env, image_size=image_size
        )
        if self._pointing_mode == "pixel":
            self._grounding: PixelGrounding | MolmoSurfaceGrounding = PixelGrounding(
                self._observations
            )
        else:
            self._grounding = MolmoSurfaceGrounding(molmo_client, self._observations)

        # Capture the initial 512x512 RGB-D boundary observation immediately.
        initial_obs = self._observations.capture(control_steps=0)
        if initial_obs.control_steps is not None:
            self._control_steps = int(initial_obs.control_steps)
        self._refs.capture(initial_obs)
        self._last_observed_id = initial_obs.observation_id

        # Warm up and populate the initial semantic map once when enabled
        # (matches XR3 v3_adapter.py:104-113 + runtime.py:37-44).
        if semantic_map is not None:
            self._semantic_map = semantic_map
        elif semantic_map_frontend is not None:
            self._semantic_map = SemanticMap(semantic_map_frontend)
        if self._semantic_map is not None:
            try:
                self._semantic_map.refresh(initial_obs)
                self._map_error = None
            except Exception as exc:
                self._map_error = f"{type(exc).__name__}: {exc}"
                logger.warning("initial semantic map refresh failed: %s", exc)

    def _register_xr3_tools(self) -> None:
        if self._pointing_mode == "pixel":
            self.add_tool(self._move_pose_pixel)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_gripper)
            self.add_tool(self._ground_pixel)
        else:
            self.add_tool(self._move_pose_molmo)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_gripper)
            self.add_tool(self._ground_molmo)
        self.add_tool(self.finish)
        self.add_tool(self.data_state)
        self.add_tool(self.data_read)
        self.add_tool(self.observe)

    # ------------------------------------------------------------------
    # Overrides for XR3 receipt preservation & argument_error wrapping
    # ------------------------------------------------------------------

    def _argument_error_serialized(self, message: str) -> ToolResult:
        try:
            operation = self._scheduler.acquire(readonly=True)
        except ToolCancelled as exc:
            return ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
            )
        try:
            return self._argument_error_result(message)
        finally:
            self._scheduler.release(operation)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Preserve XR3 structured ``argument_error`` receipts for ``robo.*`` tools."""
        tool_def = self._tools.get(name)
        if tool_def is not None and name in XR3_ACT_TOOLS:
            with self._scheduler.condition:
                if self._scheduler.closed:
                    return ToolResult(
                        data={
                            "error": "Toolkit is closed.",
                            "code": "tool_cancelled",
                            "interrupted": True,
                        }
                    )
                if self._scheduler.paused:
                    return ToolResult(
                        data={
                            "error": "Tool calls are paused.",
                            "code": "tool_cancelled",
                            "interrupted": True,
                        }
                    )
            if (
                name == "move_pose"
                and self._pointing_mode == "molmo"
                and "xyz" in input_dict
            ):
                return self._argument_error_serialized(
                    "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
                )
        result = super().execute_tool(name, input_dict)
        if (
            tool_def is not None
            and name in XR3_ACT_TOOLS
            and result.data.get("error") == f"bad arguments for {name}"
            and "errors" in result.data
        ):
            return self._argument_error_serialized(
                f"bad arguments for {name}: {result.data['errors']}"
            )
        return result

    def _argument_error_result(self, message: str) -> ToolResult:
        obs = self._observations.get()
        return ToolResult(
            data={
                "result": {
                    "status": "argument_error",
                    "error": message,
                    "motion_attempted": False,
                    "observation_id": obs.observation_id,
                    "elapsed_s": 0.0,
                },
                "state": self._snapshot_state(),
            }
        )

    # ------------------------------------------------------------------
    # State, success, and terminal helpers
    # ------------------------------------------------------------------

    @property
    def primitives(self) -> libero_tools.LiberoPrimitives:
        return self._primitives

    def _check_native_success(self) -> bool:
        env = self._primitives.env
        if hasattr(env, "check_success"):
            try:
                success = bool(env.check_success())
            except Exception as exc:
                logger.warning("native env.check_success() failed: %s", exc)
                raise
        else:
            success = bool(env.terminated)
        if success:
            self._solved = True
        return success

    def _environment_terminal(self) -> bool:
        env = self._primitives.env
        return bool(env.terminated or env.truncated)

    def solved(self) -> bool:
        return self._solved or self._check_native_success()

    def _snapshot_state(self, *, check_native_success: bool = True) -> dict[str, Any]:
        with self._state_lock:
            obs = self._observations.get()
            refs = self._refs.capture(obs)
            task_success = (
                self._check_native_success()
                if (
                    check_native_success
                    and self._stop_reason != "execution_state_unknown"
                )
                else self._solved
            )
            env_terminal = self._environment_terminal()
            map_view: dict[str, Any] | None = None
            if self._semantic_map is not None:
                raw_map = self._semantic_map.view()
                map_view = {k: v for k, v in raw_map.items() if k != "timing"}
                map_view["status"] = (
                    "unavailable"
                    if map_view["observation_id"] is None
                    else "current"
                    if map_view["observation_id"] == obs.observation_id
                    else "historical"
                )
                if self._map_error:
                    map_view["error"] = self._map_error
            return {
                "schema": STATE_SCHEMA,
                "task": self._task_language,
                "available_primitives": list(XR3_AVAILABLE_PRIMITIVES),
                "pointing_mode": self._pointing_mode,
                "observation_id": obs.observation_id,
                "robot": obs.robot(),
                "semantic_map": map_view,
                "measurements": deepcopy(self._grounding.measurements),
                "actions_executed": self._actions_executed,
                "task_success": task_success,
                "observation_refs": refs,
                "environment_terminal": env_terminal,
            }

    def _terminal_fields(
        self,
        *,
        stop_reason: str,
        status: str,
        summary: str,
    ) -> dict[str, Any]:
        self._stop_reason = stop_reason
        return {
            "_finish": True,
            "status": status,
            "summary": summary,
            "stop_reason": stop_reason,
        }

    def _post_motion_terminal(
        self, result: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if result is not None and result.get("status") == "infrastructure_error":
            return self._terminal_fields(
                stop_reason="execution_state_unknown",
                status="failure",
                summary=str(
                    result.get("error")
                    or "Unknown physical state after infrastructure error."
                ),
            )
        if self._stop_reason == "execution_state_unknown":
            return self._terminal_fields(
                stop_reason="execution_state_unknown",
                status="failure",
                summary="Previous infrastructure error left physical state unknown.",
            )
        if self._check_native_success():
            return self._terminal_fields(
                stop_reason="native_task_success",
                status="success",
                summary="Native environment reported task success.",
            )
        if self._environment_terminal():
            return self._terminal_fields(
                stop_reason="environment_terminal",
                status="failure",
                summary="Environment reached terminal state without native task success.",
            )
        return None

    def _infrastructure_error_result(
        self,
        *,
        error: str,
        observation_id: str,
        started: float,
        motion_attempted: bool = False,
    ) -> ToolResult:
        """Fail-closed structured receipt matching XR3 ``execution_state_unknown``."""
        self._actions_executed += 1
        result: dict[str, Any] = {
            "status": "infrastructure_error",
            "error": error,
            "motion_attempted": motion_attempted,
            "observation_id": observation_id,
            "elapsed_s": time.perf_counter() - started,
        }
        terminal = self._terminal_fields(
            stop_reason="execution_state_unknown",
            status="failure",
            summary=error,
        )
        return ToolResult(
            data={
                "result": result,
                "state": self._snapshot_state(check_native_success=False),
                **terminal,
            }
        )

    def _record_boundary_step(
        self,
        *,
        action_name: str,
        result_payload: dict[str, Any],
        elapsed_s: float,
    ) -> None:
        obs = self._observations.get()
        robot = obs.robot()
        try:
            with self._state.record_step(
                state={
                    "robot0_eef_pos": robot["eef_position_world_m"],
                    "robot0_eef_quat": robot["eef_quaternion_xyzw"],
                    "robot0_gripper_qpos": robot["gripper_qpos_m"],
                    "observation_id": obs.observation_id,
                },
                terminated=bool(self._primitives.env.terminated or self._solved),
                truncated=bool(self._primitives.env.truncated),
                command={"action": action_name},
                result=result_payload,
                elapsed_s=round(elapsed_s, 4),
                extras={"task_language": self._task_language},
            ):
                pass
        except Exception as exc:
            logger.warning("failed to record XR3 step %s: %s", action_name, exc)

    def _check_already_terminal_before_motion(
        self, started: float
    ) -> ToolResult | None:
        obs = self._observations.get()
        try:
            terminal = self._post_motion_terminal()
        except ToolCancelled:
            raise
        except Exception as exc:
            return self._infrastructure_error_result(
                error=f"{type(exc).__name__}: {exc}",
                observation_id=obs.observation_id,
                started=started,
                motion_attempted=False,
            )
        if terminal is None:
            return None
        is_unknown = terminal.get("stop_reason") == "execution_state_unknown"
        return ToolResult(
            data={
                "result": {
                    "status": "infrastructure_error"
                    if is_unknown
                    else "execution_failed",
                    "error": (
                        "previous infrastructure error left physical state unknown; no control executed"
                        if is_unknown
                        else "episode terminal; no control executed"
                    ),
                    "motion_attempted": False,
                    "observation_id": obs.observation_id,
                    "elapsed_s": time.perf_counter() - started,
                },
                "state": self._snapshot_state(check_native_success=not is_unknown),
                **terminal,
            }
        )

    def _apply_orientation_check(
        self,
        result: dict[str, Any],
        after_obs: Xr3Observation,
        *,
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        ori_tol: float | None,
    ) -> None:
        tol = 0.05 if ori_tol is None else float(ori_tol)
        actual_quat = after_obs.robot()["eef_quaternion_xyzw"]
        if quaternion_xyzw is not None:
            geodesic = float(
                (
                    Rotation.from_quat(quaternion_xyzw)
                    * Rotation.from_quat(actual_quat).inv()
                ).magnitude()
            )
            result["orientation_error_rad"] = {"geodesic": geodesic}
            if geodesic > tol:
                result["status"] = "execution_failed"
            return
        if target_pitch is not None or target_yaw is not None:
            errors: dict[str, float] = {}
            if target_pitch is not None:
                errors["target_pitch"] = wrap_angle(
                    float(target_pitch) - pitch_of_quat(actual_quat)
                )
            if target_yaw is not None:
                errors["target_yaw"] = wrap_angle(
                    float(target_yaw) - yaw_of_quat(actual_quat)
                )
            result["orientation_error_rad"] = errors
            if any(abs(val) > tol for val in errors.values()):
                result["status"] = "execution_failed"

    def _on_control_step(self) -> None:
        with self._state_lock:
            self._control_steps += 1

    def _finalize_motion_capture(
        self,
        result: dict[str, Any],
        *,
        motion_attempted: bool,
        cancelled: bool,
        has_ori: bool = False,
        quaternion_xyzw: list[float] | None = None,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        ori_tol: float | None = None,
    ) -> None:
        result["motion_attempted"] = motion_attempted
        with self._scheduler.condition:
            is_closed = self._scheduler.closed
        if is_closed:
            return
        try:
            after_obs = self._observations.capture(control_steps=self._control_steps)
            if after_obs.control_steps is not None:
                self._control_steps = int(after_obs.control_steps)
        except Exception as exc:
            logger.warning("failed to capture post-motion observation: %s", exc)
            if not cancelled:
                prior_error = result.get("error")
                if prior_error is not None:
                    result["execution_error"] = prior_error
                result["status"] = "infrastructure_error"
                result["error"] = f"post-motion observation capture failed: {exc}"
                result.setdefault(
                    "observation_id", self._observations.get().observation_id
                )
            return
        result["observation_id"] = after_obs.observation_id
        if not cancelled and self._semantic_map is not None:
            try:
                self._semantic_map.refresh(after_obs)
                self._map_error = None
                result["semantic_refresh_s"] = self._semantic_map.last_timing[
                    "refresh_s"
                ]
            except Exception as exc:
                self._map_error = f"{type(exc).__name__}: {exc}"
                result["map_error"] = self._map_error
                logger.warning("semantic map refresh failed: %s", exc)
        if not cancelled and has_ori and "execution" in result:
            self._apply_orientation_check(
                result,
                after_obs,
                quaternion_xyzw=quaternion_xyzw,
                target_pitch=target_pitch,
                target_yaw=target_yaw,
                ori_tol=ori_tol,
            )

    def _run_move_pose(
        self,
        *,
        xyz: list[float] | None,
        target: PixelTarget | MolmoTarget | None,
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        gripper: GripCommand,
        max_steps: int | None,
        tol: float,
        step_clip: float | None,
        action_scale: float | None,
        pitch_step: float | None,
        yaw_step: float | None,
        ori_tol: float | None,
        explanation: str | None,
    ) -> ToolResult:
        del explanation  # Logged by caller; never forwarded to controller.
        started = time.perf_counter()

        # Validate combinations before touching hardware/sim.
        if self._pointing_mode == "molmo" and xyz is not None:
            return self._argument_error_result(
                "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
            )
        if xyz is not None and target is not None:
            return self._argument_error_result("supply exactly one of xyz or target")
        has_ori = (
            quaternion_xyzw is not None
            or target_pitch is not None
            or target_yaw is not None
        )
        if xyz is None and target is None and not has_ori:
            return self._argument_error_result(
                "supply a position or orientation target"
            )
        if quaternion_xyzw is not None:
            if target_pitch is not None or target_yaw is not None:
                return self._argument_error_result(
                    "choose quaternion_xyzw or legacy pitch/yaw"
                )
            q_arr = np.asarray(quaternion_xyzw, dtype=float)
            if abs(float(np.linalg.norm(q_arr)) - 1.0) > 0.01:
                return self._argument_error_result(
                    "quaternion_xyzw must be unit length"
                )
        if not has_ori and any(v is not None for v in (pitch_step, yaw_step, ori_tol)):
            return self._argument_error_result(
                "pitch_step, yaw_step and ori_tol require an orientation target"
            )
        try:
            resolve_gripper_cmd(gripper)
        except ValueError as exc:
            return self._argument_error_result(str(exc))

        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        result: dict[str, Any] = {}
        motion_attempted = False
        self._acts_since_observe = True

        # Resolve target XYZ.
        target_xyz: list[float]
        if target is not None:
            try:
                if isinstance(target, PixelTarget):
                    point = self._grounding.ground_pixel(
                        target.pixel_xy, target.camera, target.observation_id
                    )
                else:
                    point = self._grounding.ground(target.query, target.camera)
            except ToolCancelled:
                raise
            except (ValueError, TypeError) as exc:
                return self._argument_error_result(str(exc))
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=before.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            if not point["found"]:
                self._actions_executed += 1
                result = {
                    "status": "localization_failed",
                    "grounding": point,
                    "motion_attempted": False,
                    "observation_id": before.observation_id,
                    "elapsed_s": time.perf_counter() - started,
                }
                return ToolResult(
                    data={"result": result, "state": self._snapshot_state()}
                )
            target_xyz = (
                np.asarray(point["world_xyz"], dtype=float)
                + np.asarray(target.offset_xyz, dtype=float)
            ).tolist()
            result["grounding"] = point
        elif xyz is not None:
            target_xyz = [float(v) for v in xyz]
        else:
            target_xyz = list(before.robot()["eef_position_world_m"])

        # Execute native OSC servo.
        motion_attempted = True
        native_tool = "move_pose" if has_ori else "move_to"
        native_args: dict[str, Any] = {"xyz": target_xyz, "tol": float(tol)}
        if has_ori:
            native_args["gripper"] = 0.0 if gripper == "hold" else float(gripper)
            if quaternion_xyzw is not None:
                native_args["quaternion_xyzw"] = [float(v) for v in quaternion_xyzw]
            if target_pitch is not None:
                native_args["target_pitch"] = float(target_pitch)
            if target_yaw is not None:
                native_args["target_yaw"] = float(target_yaw)
            if max_steps is not None:
                native_args["max_steps"] = int(max_steps)
            if step_clip is not None:
                native_args["step_clip"] = float(step_clip)
            if action_scale is not None:
                native_args["action_scale"] = float(action_scale)
            if pitch_step is not None:
                native_args["pitch_step"] = float(pitch_step)
            if yaw_step is not None:
                native_args["yaw_step"] = float(yaw_step)
            if ori_tol is not None:
                native_args["ori_tol"] = float(ori_tol)
        else:
            native_args["gripper"] = gripper
            if max_steps is not None:
                native_args["max_steps"] = int(max_steps)
            if step_clip is not None:
                native_args["step_clip"] = float(step_clip)
            if action_scale is not None:
                native_args["action_scale"] = float(action_scale)

        cancelled = False
        try:
            if has_ori:
                raw = move_pose_xr3(
                    self._primitives,
                    **native_args,
                    on_step=self._on_control_step,
                )
            else:
                raw = move_to_xr3(
                    self._primitives,
                    **native_args,
                    on_step=self._on_control_step,
                )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool=native_tool,
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=motion_attempted,
                cancelled=cancelled,
                has_ori=has_ori,
                quaternion_xyzw=quaternion_xyzw,
                target_pitch=target_pitch,
                target_yaw=target_yaw,
                ori_tol=ori_tol,
            )

        self._actions_executed += 1
        result["elapsed_s"] = time.perf_counter() - started
        self._record_boundary_step(
            action_name="move_pose",
            result_payload=result,
            elapsed_s=result["elapsed_s"],
        )
        is_infra = result.get("status") == "infrastructure_error"
        payload: dict[str, Any] = {
            "result": result,
            "state": self._snapshot_state(check_native_success=not is_infra),
        }
        if terminal := self._post_motion_terminal(result):
            payload.update(terminal)
        return ToolResult(data=payload)

    # ------------------------------------------------------------------
    # Registered robo.* primitives
    # ------------------------------------------------------------------

    @tool(name="move_pose")
    def _move_pose_pixel(
        self,
        xyz: Vec3 | None = None,
        target: PixelTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] | None = None,
        tol: Annotated[float, Field(gt=0)] = 0.012,
        step_clip: Annotated[float, Field(gt=0)] | None = None,
        action_scale: Annotated[float, Field(gt=0)] | None = None,
        pitch_step: Annotated[float, Field(gt=0)] | None = None,
        yaw_step: Annotated[float, Field(gt=0)] | None = None,
        ori_tol: Annotated[float, Field(gt=0)] | None = None,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Absolute native OSC pose servo. Omit orientation to hold it; omit xyz/target to rotate in place.

        Args:
            xyz: Absolute world-frame target [x, y, z] in meters. Mutually exclusive with target.
            target: Pixel surface target {pixel_xy: [col, row], observation_id, camera, offset_xyz}. Mutually exclusive with xyz.
            quaternion_xyzw: Absolute world-from-EEF unit quaternion [x, y, z, w]. Mutually exclusive with target_pitch/target_yaw.
            target_pitch: Absolute native tilt radians atan2(R[1,2], -R[2,2]); not Euler Y pitch.
            target_yaw: Absolute world-Z heading radians atan2(R[1,0], R[0,0]).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 80 position-only, 150 with orientation).
            tol: Position tolerance in meters (default 0.012).
            step_clip: Per-step translation cap in meters (default 0.025 position-only, 0.02 with orientation).
            action_scale: OSC translation scale (default 0.05).
            pitch_step: Per-step pitch/rotation cap in radians (default 0.08).
            yaw_step: Per-step yaw/rotation cap in radians (default 0.08).
            ori_tol: Orientation tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=xyz,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            target_pitch=target_pitch,
            target_yaw=target_yaw,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            step_clip=step_clip,
            action_scale=action_scale,
            pitch_step=pitch_step,
            yaw_step=yaw_step,
            ori_tol=ori_tol,
            explanation=explanation,
        )

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: MolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] | None = None,
        tol: Annotated[float, Field(gt=0)] = 0.012,
        step_clip: Annotated[float, Field(gt=0)] | None = None,
        action_scale: Annotated[float, Field(gt=0)] | None = None,
        pitch_step: Annotated[float, Field(gt=0)] | None = None,
        yaw_step: Annotated[float, Field(gt=0)] | None = None,
        ori_tol: Annotated[float, Field(gt=0)] | None = None,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Absolute native OSC pose servo (Molmo mode: use target.query + offset_xyz; direct xyz is disabled).

        Args:
            target: Molmo surface target {query, camera, offset_xyz}. Omit for orientation-only motion.
            quaternion_xyzw: Absolute world-from-EEF unit quaternion [x, y, z, w]. Mutually exclusive with target_pitch/target_yaw.
            target_pitch: Absolute native tilt radians atan2(R[1,2], -R[2,2]); not Euler Y pitch.
            target_yaw: Absolute world-Z heading radians atan2(R[1,0], R[0,0]).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 80 position-only, 150 with orientation).
            tol: Position tolerance in meters (default 0.012).
            step_clip: Per-step translation cap in meters (default 0.025 position-only, 0.02 with orientation).
            action_scale: OSC translation scale (default 0.05).
            pitch_step: Per-step pitch/rotation cap in radians (default 0.08).
            yaw_step: Per-step yaw/rotation cap in radians (default 0.08).
            ori_tol: Orientation tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=None,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            target_pitch=target_pitch,
            target_yaw=target_yaw,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            step_clip=step_clip,
            action_scale=action_scale,
            pitch_step=pitch_step,
            yaw_step=yaw_step,
            ori_tol=ori_tol,
            explanation=explanation,
        )

    @tool
    def move_delta(
        self,
        dxyz: Vec3 | None = None,
        rotation_vector_world: Vec3 | None = None,
        delta_pitch: float | None = None,
        delta_yaw: float | None = None,
        pitch_step: Annotated[float, Field(gt=0)] | None = None,
        yaw_step: Annotated[float, Field(gt=0)] | None = None,
        ori_tol: Annotated[float, Field(gt=0)] | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] = 120,
        step_clip: Annotated[float, Field(gt=0)] = 0.008,
        tol: Annotated[float, Field(gt=0)] = 0.003,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Relative world-XYZ and orientation increment, jointly executed via native OSC.

        Args:
            dxyz: World-axis displacement [dx, dy, dz] in meters (default [0, 0, 0]; norm <= 0.30 m; nonzero for pure translation).
            rotation_vector_world: World-axis rotation vector [rx, ry, rz] in radians; R_goal = Exp(v) @ R_start. Mutually exclusive with delta_pitch/delta_yaw.
            delta_pitch: Relative increment in native pitch (radians) added to start pitch.
            delta_yaw: Relative increment in world-Z yaw (radians) added to start yaw.
            pitch_step: Per-step pitch/rotation cap in radians (rotation only).
            yaw_step: Per-step yaw/rotation cap in radians (rotation only).
            ori_tol: Orientation tolerance in radians (rotation only).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 120; <= 1000 for pure translation).
            step_clip: Per-step translation cap in meters (default 0.008; <= 0.025 for pure translation).
            tol: Position tolerance in meters (default 0.003; <= 0.02 for pure translation).
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()

        dxyz_vec = [0.0, 0.0, 0.0] if dxyz is None else [float(v) for v in dxyz]
        delta = np.asarray(dxyz_vec, dtype=float)
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > MAX_DELTA_NORM_M:
            return self._argument_error_result(
                f"dxyz norm {delta_norm:.4f} m exceeds maximum {MAX_DELTA_NORM_M:.2f} m"
            )
        if rotation_vector_world is not None and (
            delta_pitch is not None or delta_yaw is not None
        ):
            return self._argument_error_result(
                "choose rotation_vector_world or legacy pitch/yaw increments"
            )
        has_rot = (
            rotation_vector_world is not None
            or delta_pitch is not None
            or delta_yaw is not None
        )
        if not has_rot and any(v is not None for v in (pitch_step, yaw_step, ori_tol)):
            return self._argument_error_result(
                "rotation servo options require rotation_vector_world, delta_pitch, or delta_yaw"
            )
        try:
            resolve_gripper_cmd(gripper)
        except ValueError as exc:
            return self._argument_error_result(str(exc))

        if not has_rot:
            if (
                not 0.0 < delta_norm <= MAX_DELTA_NORM_M
                or not 1 <= max_steps <= 1000
                or not 0.0 < step_clip <= 0.025
                or not 0.0 < tol <= 0.02
            ):
                return self._argument_error_result(
                    "bounded finite nonzero XYZ increment (<= 0.30 m) and servo limits required"
                )

        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        self._acts_since_observe = True

        # Rotation-carrying move_delta rewrites to absolute move_pose from execution-start pose.
        if has_rot:
            robot = before.robot()
            start_pos = np.asarray(robot["eef_position_world_m"], dtype=float)
            start_quat = robot["eef_quaternion_xyzw"]
            target_xyz = (start_pos + delta).tolist()
            q_goal: list[float] | None = None
            t_pitch: float | None = None
            t_yaw: float | None = None
            if rotation_vector_world is not None:
                goal_rot = Rotation.from_rotvec(
                    np.asarray(rotation_vector_world, dtype=float)
                ) * Rotation.from_quat(start_quat)
                q_goal = goal_rot.as_quat().tolist()
            else:
                cur_pitch = pitch_of_quat(start_quat)
                cur_yaw = yaw_of_quat(start_quat)
                t_pitch = (
                    None if delta_pitch is None else cur_pitch + float(delta_pitch)
                )
                t_yaw = None if delta_yaw is None else cur_yaw + float(delta_yaw)
            # Note: in Molmo mode, move_delta -> move_pose uses internal _execute_absolute_pose
            # without triggering the external Molmo xyz ban (matches XR3 NativeRuntime.execute).
            return self._execute_delta_pose(
                target_xyz=target_xyz,
                quaternion_xyzw=q_goal,
                target_pitch=t_pitch,
                target_yaw=t_yaw,
                gripper=gripper,
                max_steps=max_steps,
                step_clip=step_clip,
                tol=tol,
                pitch_step=pitch_step,
                yaw_step=yaw_step,
                ori_tol=ori_tol,
                started=started,
            )

        # Pure translation path.
        native_args = {
            "dxyz": dxyz_vec,
            "gripper": gripper,
            "max_steps": int(max_steps),
            "step_clip": float(step_clip),
            "tol": float(tol),
        }
        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = move_delta_xr3(
                self._primitives,
                **native_args,
                on_step=self._on_control_step,
            )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool="move_delta",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
            )

        self._actions_executed += 1
        result["elapsed_s"] = time.perf_counter() - started
        self._record_boundary_step(
            action_name="move_delta",
            result_payload=result,
            elapsed_s=result["elapsed_s"],
        )
        is_infra = result.get("status") == "infrastructure_error"
        payload: dict[str, Any] = {
            "result": result,
            "state": self._snapshot_state(check_native_success=not is_infra),
        }
        if terminal := self._post_motion_terminal(result):
            payload.update(terminal)
        return ToolResult(data=payload)

    def _execute_delta_pose(
        self,
        *,
        target_xyz: list[float],
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        gripper: GripCommand,
        max_steps: int,
        step_clip: float,
        tol: float,
        pitch_step: float | None,
        yaw_step: float | None,
        ori_tol: float | None,
        started: float,
    ) -> ToolResult:
        native_args: dict[str, Any] = {
            "xyz": target_xyz,
            "gripper": 0.0 if gripper == "hold" else float(gripper),
            "max_steps": int(max_steps),
            "step_clip": float(step_clip),
            "tol": float(tol),
        }
        if quaternion_xyzw is not None:
            native_args["quaternion_xyzw"] = quaternion_xyzw
        if target_pitch is not None:
            native_args["target_pitch"] = target_pitch
        if target_yaw is not None:
            native_args["target_yaw"] = target_yaw
        if pitch_step is not None:
            native_args["pitch_step"] = float(pitch_step)
        if yaw_step is not None:
            native_args["yaw_step"] = float(yaw_step)
        if ori_tol is not None:
            native_args["ori_tol"] = float(ori_tol)

        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = move_pose_xr3(
                self._primitives,
                **native_args,
                on_step=self._on_control_step,
            )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool="move_pose",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
                has_ori=True,
                quaternion_xyzw=quaternion_xyzw,
                target_pitch=target_pitch,
                target_yaw=target_yaw,
                ori_tol=ori_tol,
            )

        self._actions_executed += 1
        result["elapsed_s"] = time.perf_counter() - started
        self._record_boundary_step(
            action_name="move_delta",
            result_payload=result,
            elapsed_s=result["elapsed_s"],
        )
        is_infra = result.get("status") == "infrastructure_error"
        payload: dict[str, Any] = {
            "result": result,
            "state": self._snapshot_state(check_native_success=not is_infra),
        }
        if terminal := self._post_motion_terminal(result):
            payload.update(terminal)
        return ToolResult(data=payload)

    @tool
    def set_gripper(
        self,
        gripper: float,
        steps: Annotated[int, Field(gt=0)] = 5,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Hold end-effector pose and drive fingers for ``steps`` controls: -1 opens, +1 closes, 0 holds. Use -1 with steps=20 to release.

        Args:
            gripper: Gripper command (-1 opens, +1 closes, 0 preserves actuator target).
            steps: Number of environment control steps (default 5).
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        if not math.isfinite(float(gripper)):
            return self._argument_error_result("gripper must be a finite number")

        if early := self._check_already_terminal_before_motion(started):
            return early

        self._acts_since_observe = True
        native_args = {"gripper": float(gripper), "steps": int(steps)}
        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = set_gripper_xr3(
                self._primitives,
                **native_args,
                on_step=self._on_control_step,
            )
            result.update(
                status="execution_failed" if raw.get("error") else "completed",
                native_tool="set_gripper",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
            )

        self._actions_executed += 1
        result["elapsed_s"] = time.perf_counter() - started
        self._record_boundary_step(
            action_name="set_gripper",
            result_payload=result,
            elapsed_s=result["elapsed_s"],
        )
        is_infra = result.get("status") == "infrastructure_error"
        payload: dict[str, Any] = {
            "result": result,
            "state": self._snapshot_state(check_native_success=not is_infra),
        }
        if terminal := self._post_motion_terminal(result):
            payload.update(terminal)
        return ToolResult(data=payload)

    @tool(name="ground", readonly=True)
    def _ground_pixel(
        self,
        pixel_xy: PixelXY,
        observation_id: Annotated[str, Field(min_length=1)],
        camera: CameraName = "agentview",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Back-project a selected [column, row] pixel from the current cached 512x512 RGB-D frame to world XYZ meters. Read-only; does not step or re-render.

        Args:
            pixel_xy: 0-based [column, row] pixel (origin top-left, col rightward, row downward).
            observation_id: Current observation_id matching the image where pixel_xy was selected.
            camera: Camera name ('agentview' or 'wrist', default 'agentview').
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            if self._stop_reason == "execution_state_unknown":
                obs = self._observations.get()
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; no grounding executed",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            self._acts_since_observe = True
            raw = self._grounding.ground_pixel(pixel_xy, camera, observation_id)
            raw["status"] = "completed" if raw["found"] else "localization_failed"
            raw["motion_attempted"] = False
            raw["elapsed_s"] = time.perf_counter() - started
            self._actions_executed += 1
            state = self._snapshot_state()
        return ToolResult(data={"result": raw, "state": state})

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: CameraName = "agentview",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Locate one visible surface point matching ``query`` in the current cached 512x512 RGB-D frame via Molmo and return world XYZ meters. Read-only.

        Args:
            query: Visual description of the target object/part.
            camera: Camera name ('agentview' or 'wrist', default 'agentview').
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            obs = self._observations.get()
            if self._stop_reason == "execution_state_unknown":
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; no grounding executed",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            self._acts_since_observe = True
            try:
                raw = self._grounding.ground(query, camera)
            except ToolCancelled:
                raise
            except (ValueError, TypeError) as exc:
                return self._argument_error_result(str(exc))
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            raw["status"] = "completed" if raw["found"] else "localization_failed"
            raw["motion_attempted"] = False
            raw["elapsed_s"] = time.perf_counter() - started
            self._actions_executed += 1
            state = self._snapshot_state()
        return ToolResult(data={"result": raw, "state": state})

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Request task completion. ``status='success'`` requires native task_success=true; otherwise returns ``task_not_complete`` and continues.

        Args:
            status: success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains.
            summary: Concise final summary.
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            self._acts_since_observe = True
            obs = self._observations.get()
            if self._stop_reason == "execution_state_unknown":
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; cannot confirm finish",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            native_success = self._check_native_success()
            accepted = status != "success" or native_success
            result: dict[str, Any] = {
                "status": "completed" if accepted else "task_not_complete",
                "task_success": native_success,
                "finish_requested": status,
                "summary": summary,
                "motion_attempted": False,
                "observation_id": obs.observation_id,
                "elapsed_s": time.perf_counter() - started,
            }
            self._actions_executed += 1
            payload: dict[str, Any] = {
                "result": result,
                "state": self._snapshot_state(),
            }
            if accepted:
                payload.update(
                    self._terminal_fields(
                        stop_reason="finish_requested",
                        status=status,
                        summary=summary,
                    )
                )
        return ToolResult(data=payload)

    # ------------------------------------------------------------------
    # data.* and host-only observe tools
    # ------------------------------------------------------------------

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: eef_position_world_m float[3] in world meters; eef_quaternion_xyzw float[4]; gripper_qpos_m finger joint positions in meters, not opening width; control_steps int or None.
        robot.contact: dict: available bool. When available, contacts.left/right are lists of {token: str, world_contact_xyz: float[3] in world meters, normal_force_n: float}. Tokens are not semantic-map IDs. These LIBERO simulator pad readings do not prove stable possession; unavailable does not mean no contact.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        """
        return ToolResult(data=self._snapshot_state())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._state_lock:
            encoded = self._refs.read_wire(ref)
        return ToolResult(data=encoded)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached XR3 state and 512x512 agentview + wrist PNGs."""
        with self._state_lock:
            obs = self._observations.get()
            # Rotate observation refs on every turn boundary after any primitive
            # activity or observation update (matching XR3 prepare() semantics),
            # while keeping consecutive observe() calls with no intervening acts
            # idempotent.
            if self._acts_since_observe or obs.observation_id != self._last_observed_id:
                self._refs.clear()
                self._refs.capture(obs)
                self._last_observed_id = obs.observation_id
                self._acts_since_observe = False
            state = self._snapshot_state()
            image_metas, pngs = obs.observe_images()
        return ToolResult(
            data={"state": state, "images": image_metas},
            images=pngs,
        )

    def close(self) -> None:
        """Save the episode video on close."""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as exc:
            logger.warning("failed to save episode video: %s", exc)
