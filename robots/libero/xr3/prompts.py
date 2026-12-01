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

"""LIBERO robot-specific system prompt sections for XR3 stateless code mode.

Robot-agnostic protocol sections (single-cell submission, stdout exclusion,
persistence/task budget, and history policy) live in the core loop and are
deliberately not duplicated here.
"""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt.utils import PromptNode

XR3_PRIMITIVE_NAMES: tuple[str, ...] = (
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
)

_GENERAL_PREFIX = """Control this LIBERO Panda through persistent Python cells. The task and the
Python API reference below are fixed; each observation update supplies the current state and
current agentview/wrist 512 RGB images. Use measured world XYZ and radians.
The exposed native motion primitives remain usable before and after grasping.
move_delta accepts dxyz=[dx,dy,dz] in WORLD meters and optional delta_pitch /
delta_yaw in radians, relative to the current measured native pitch/yaw angles.
All components may change together. Omit dxyz for pure rotation; omitted angles
hold orientation. move_pose combines absolute XYZ and target_pitch/target_yaw;
omit XYZ for orientation-only motion. Omitted pose components stay unchanged.
For full three-axis orientation prefer move_pose(quaternion_xyzw=[x,y,z,w])
for an absolute world-from-EEF unit quaternion, or
move_delta(rotation_vector_world=[rx,ry,rz]) for a relative WORLD-axis rotation
vector in radians. Its direction is the rotation axis and its norm is the angle;
it is NOT three Euler angles. Positive angles follow the right-hand rule.
The relative goal is R_goal = Exp(vector) @ R_start, using execution-start pose.
For example rotation_vector_world=[0,0.12,0] rotates +0.12 rad about WORLD Y.
Combine dxyz and rotation_vector_world to translate and rotate simultaneously.
Do not combine quaternion_xyzw with target_pitch/target_yaw, or
rotation_vector_world with delta_pitch/delta_yaw, in the same call.
In Molmo mode an orientation-only quaternion needs no target; translation still
requires a descriptive target, never direct xyz. Omitted orientation keeps the
existing hold behavior. Inspect final quaternion and orientation_error_rad;
completed motion does not imply successful grasping.
Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a
fresh observation; move the wrist camera with move_pose to inspect another view.
The public primitives are move_pose, move_delta, set_gripper, ground,
and finish. gripper=0 or 'hold' preserves
the actuator target/preload, not zero force. -1 opens; +1 closes.
"""

_GENERAL_PIXEL_POINTING = """Select pixels YOURSELF in the current agentview/wrist 512x512 images.
Molmo is disabled. ground accepts pixel_xy=[column,row], camera and the current
observation_id, returning measured world XYZ from depth. Origin is top-left;
columns increase rightward and rows downward. move_pose may instead use
target={pixel_xy:[u,v],camera:...,observation_id:...,offset_xyz:[dx,dy,dz]}.
Use a visible surface pixel, inspect the returned point and choose gripper
offset/orientation yourself. Move the wrist camera with move_pose if unclear.
Use move_pose/move_delta and set_gripper for grasping and articulated contacts.
"""

_GENERAL_MOLMO_POINTING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
move_pose.target with query, camera and optional offset_xyz. A previous ground
result does not authorize direct xyz; use its descriptive target again.
Orientation-only move_pose and relative move_delta remain available.
Treat Molmo as your spatial pointing eyes. You can request a particular visible
point by describing it precisely, not just an object name: identify the object
by color/shape/markings, its position relative to visible landmarks, the exact
part (handle midpoint, rim corner, exposed edge, interior floor), and nearby
look-alikes to exclude. Name the camera whose current image you are describing.
For example: target={query:"midpoint of the exposed gray handle on the lower
open drawer, below the bowl, not the upper drawer handle",camera:"wrist",
offset_xyz:[0,0,0.05]}. Do not assume only category centers can be selected.
Molmo can locate many such visible points, including useful placement surfaces;
if uncertain, improve the description or viewpoint instead of inventing world
XYZ or hiding an absolute target inside offset_xyz. Offsets are relative world
meter adjustments from the measured surface, selected for gripper clearance.
It may fail or select a different part: inspect its returned
pixel/XYZ and current images. A surface measurement is not a full gripper pose;
choose appropriate offset_xyz, approach and orientation. When identity or
geometry is unclear, move the wrist camera with move_pose and look again.
Automatic cuRobo pick is disabled. Use ground for visible surface points,
choose gripper offset/orientation, approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place.
"""

_GENERAL_SUFFIX = """Judge possession from images, finger positions and raw contact feedback yourself.
Pad readings cover finger pads, not every robot contact; their absence alone
does not prove an empty hand.
Do not release because a backend certificate is absent. Observe real progress.
An observation may be historical; use its explicit observation_id. Labels and
object associations are estimates. Native task_success is the final verdict."""

TEACHER_EXPLANATION = """Include an ENGLISH explanation keyword argument in every single-ACT robo method call: one or two short user-facing sentences stating
what you intend to do and the expected observable effect. For ground describe
the selected object/part. For motion describe the target or relative offset,
grip command and expected contact/clearance. For rotation explicitly state
absolute target vs relative increment, rotation axis/frame, sign and magnitude in radians
(and approximate degrees if useful), and the intended physical orientation.
For example: move_delta(delta_yaw=0.1, explanation="Rotate yaw by +0.1 rad
(about 5.7 degrees) from the measured heading while holding grip to align the
fingers with the visible edge."). Use Python keyword arguments inside the submitted cell.
Report the decision summary only; do not provide hidden chain-of-thought.
explanation is a log annotation, not a motion instruction or success claim."""

MOTION_GUIDANCE = """Motion and contact guidance for the merged primitives:
- Rotation meanings: target_pitch / target_yaw in move_pose are ABSOLUTE
  native measured angles; delta_pitch / delta_yaw in move_delta are increments
  from the angles measured immediately before execution, not velocity commands.
  All angles are radians: pi/2=1.5708 (90 degrees), pi=3.1416 (180 degrees).
  With R the world-from-EEF matrix from quaternion [x,y,z,w], native pitch is
  atan2(R[1,2],-R[2,2]); native yaw is atan2(R[1,0],R[0,0]). This pitch is a
  controller-specific tilt, not a generic Euler Y angle. Near the default
  downward orientation and zero yaw, pitch=0 points tool Z down, +pi/2 tilts
  toward world +Y, -pi/2 toward -Y. Yaw is world-Z heading of tool X, positive
  from +X toward +Y. Do not infer rotation sign from image left/right; use the
  measured pose and verify small changes, especially at large coupled tilts.
  Example: move_delta(delta_pitch=0.1,delta_yaw=-0.1) rotates in place by
  about +5.7 / -5.7 degrees; add dxyz to translate simultaneously. In Molmo
  mode, move_pose(target_pitch=0,target_yaw=0) rotates at the current position;
  moving and rotating together uses a descriptive target, never direct xyz.
  Omitted angles preserve orientation; explicit zero is an absolute zero goal
  in move_pose but a zero increment in move_delta. For full three-axis rotation use move_pose(quaternion_xyzw=[x,y,z,w]) or move_delta(rotation_vector_world=[rx,ry,rz]). Quaternion is absolute world-from-EEF; the relative rotation vector is in WORLD axes, radians, left-multiplied onto the execution-start orientation. Do not mix these with legacy pitch/yaw in one call. Positive rotation follows the right-hand rule. Omit orientation to hold it.
- Use world meters for XYZ and radians for rotation vectors and legacy pitch/yaw. These native OSC servos
  are not cuRobo collision-checked trajectories. Inspect the current images.
- For a long transfer, lift to a clearance height visible in the scene, traverse
  through 2-3 intermediate waypoints, then lower near the destination. Avoid a
  single horizontal jump greater than 0.30 m: native OSC can flip configuration
  or stall. Use modest waypoints for both absolute and relative movement.
- move_pose with only XYZ preserves orientation. If cabinet-front / low-shelf
  motion stalls, change position AND pitch/yaw together with move_pose, or use
  dxyz plus delta_pitch/delta_yaw in move_delta. Repeating a fixed-orientation
  move or merely increasing max_steps does not resolve a contact or singularity.
- move_delta without rotation keeps the existing translation defaults: at most
  0.30 m per request, step_clip default 0.008 m and at most 0.025 m, tol default
  0.003 m, max_steps default 120. Use small increments near contact. step_clip
  is a per-control-step translation cap, not the requested total displacement.
- For move_pose, position-only defaults are 80 steps / step_clip 0.025 m;
  an orientation target uses the joint position-orientation servo with defaults
  150 steps / step_clip 0.02 m. Position tol defaults to 0.012 m, orientation
  tol to 0.05 rad. A relative rotation uses move_delta's 120-step / 0.008 m /
  0.003 m defaults. Tune only as needed and check the achieved pose.
- Carry with gripper='hold' (or numeric 0). set_gripper(+1, steps=...) closes
  while retaining the current end-effector pose and can firm up a grip.
  set_gripper(-1, steps=20) opens at the current pose; then retreat and inspect
  support/placement. Omitted set_gripper steps means 5, not 20.
- For an articulated handle, establish contact/grip, then use short held-grip
  moves and adapt the direction to the observed hinge/slide motion. A curved
  path can require simultaneous changes of multiple XYZ components. Do not
  open the gripper just because an intermediate motion missed its endpoint.
- An execution_failed result can still mean partial movement/contact. Compare
  requested and achieved poses, finger readings and images before retrying.
  A completed motion alone does not certify possession or task completion.
- Use agentview for global layout and wrist for nearby details, occlusions and
  container interiors. If identity or depth is unclear, move the wrist camera
  and inspect the fresh images. Pixel coordinates must match that camera and
  observation. A measured visible surface point needs a chosen gripper offset;
  it is not automatically the object's center, container center or grasp pose.
  Multiple ground calls on visible points can help estimate a center; only
  single-point grounding is implemented here, not rectangular region sampling."""


def move_delta_guidance(
    reference_view: str = "agentview", *, python: bool = True
) -> str:
    """Shared camera-to-world displacement guidance (ported from XR3 coordinate_prompt.py)."""
    guidance = (
        f"Use {reference_view} as the primary visual reference for motion direction. "
        "move_delta.dxyz is a displacement in this environment's world axes, in "
        "meters, from the measured end-effector position at execution start. "
        "Image directions depend on the camera orientation. Use the calibration "
        "of the current view when converting image directions to world directions."
    )
    if python:
        guidance += (
            " Read the current camera's world_from_camera via data.read() and "
            "state observation_refs. The first three columns of its rotation block "
            "point image-right, image-down and optical-forward in world coordinates. "
            "Multiply a metric camera-frame displacement by that rotation block. "
            "For motion along a table or canvas, project the direction onto its "
            "plane and normalize before scaling to the desired distance."
        )
    return guidance


SEMANTIC_MAP_ENABLED_GUIDANCE = (
    "Semantic map enabled: coarse segmented regions, category guesses and surface "
    "bounds are estimates, not verified object identities or complete geometry. "
    "IDs can change after motion; overlapping regions can duplicate one object. "
    "observed means seen this capture, historical means not refreshed. Relations "
    "are estimated near/above only, not containment, possession or task success. "
    "Compare with current images and ground measurements."
)

SEMANTIC_MAP_DISABLED_GUIDANCE = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback; do not assume "
    "missing map information has been verified."
)

MAP_INPUT_GUIDANCE = (
    "The model-visible semantic_map is a compact JSON table: zip columns with each objects row; "
    "zip view_columns with each views row and relation_columns with each relations row. "
    "source is an index into sources (null means unknown), preserving observation IDs. "
    "center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses "
    "or full object extents. verified flags are [identity,label], not implied by category. "
    "historical rows and non-fresh views remain historical; near/above estimates do not prove "
    "containment or success. Python data.state() and ACT execution keep the original detailed "
    "state contract; this table is only the model-input presentation."
)


def code_system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return LIBERO's XR3 robot-specific operating sections for ``code_system``."""
    vars_ = variables or {}
    pointing_mode = str(vars_.get("pointing_mode", "pixel"))
    if pointing_mode not in {"pixel", "molmo"}:
        raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")

    pointing_block = (
        _GENERAL_PIXEL_POINTING if pointing_mode == "pixel" else _GENERAL_MOLMO_POINTING
    )
    general = _GENERAL_PREFIX + pointing_block + _GENERAL_SUFFIX
    if vars_.get("code_explanation"):
        general += "\n" + TEACHER_EXPLANATION

    semantic_map_enabled = bool(vars_.get("semantic_map_enabled", False))
    semantic_map_block = (
        (
            SEMANTIC_MAP_ENABLED_GUIDANCE
            if semantic_map_enabled
            else SEMANTIC_MAP_DISABLED_GUIDANCE
        )
        + "\n"
        + MAP_INPUT_GUIDANCE
    )

    task_text = vars_.get("task_language")
    if not isinstance(task_text, str) or not task_text.strip():
        raw_task = vars_.get("task")
        task_text = (
            raw_task.strip() if isinstance(raw_task, str) and raw_task.strip() else None
        )
    else:
        task_text = task_text.strip()

    sections: dict[str, PromptNode] = {
        "GENERAL": general,
        "NATIVE_MOTION_DETAILS": (
            MOTION_GUIDANCE + "\n" + move_delta_guidance("agentview", python=True)
        ),
        "SEMANTIC_MAP": semantic_map_block,
        "CAPABILITIES": "Enabled ACT primitives: "
        + ", ".join(sorted(XR3_PRIMITIVE_NAMES)),
    }
    if task_text is not None:
        sections["TASK"] = task_text
    return sections
