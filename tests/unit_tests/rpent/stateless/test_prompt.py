# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for stateless code-policy prompt rendering and core purity."""

from __future__ import annotations

from pathlib import Path

from rpent.prompt.stateless_code import (
    QWEN_PYTHON_FORMAT,
    adapt_stateless_system_prompt,
    stateless_code_api_reference,
    system_prompt,
)
from rpent.prompt.utils import format_prompt
from rpent.tools.base import ToolResult, tool


def test_stateless_system_prompt_sections_and_explanation_toggle():
    rendered = format_prompt(system_prompt())
    assert "accepted=true" in rendered
    assert "NEVER included in model feedback" in rendered
    assert "No context or previous_cell is injected." in rendered
    assert "No derived image output is supported." in rendered
    assert "budget.task_cells_remaining" in rendered
    assert "can exceed `max_act_calls` without exhausting the task" in rendered
    assert (
        "finger/contact\nfeedback" in rendered or "finger/contact feedback" in rendered
    )
    assert "act_range=[start,end]" in rendered
    assert "Action explanation" not in rendered

    with_expl = format_prompt(system_prompt({"code_explanation": True}))
    assert "Action explanation" in with_expl
    assert "explanation" in with_expl


def test_prompt_bundle_deduplicates_robot_supplied_explanation_guidance():
    from rpent.robots.prompt_bundle import PromptBundle

    def robot_with_explanation(variables):
        body = "Robot motion rules."
        if (variables or {}).get("code_explanation"):
            body += (
                "\nInclude an ENGLISH explanation keyword argument in every "
                "single-ACT robo method call: state target and expected effect."
            )
        return {"GENERAL": body}

    def robot_without_explanation(variables):
        del variables
        return {"GENERAL": "Robot motion rules only."}

    vars_on = {
        "policy_mode": "code",
        "planner": "stateless",
        "code_explanation": True,
        "code_policy_api": "### robo.finish()",
    }

    bundle_custom = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=robot_with_explanation,
    )
    rendered_custom = bundle_custom.render("system", variables=vars_on)
    assert "Include an ENGLISH explanation keyword argument" in rendered_custom
    assert "Action explanation" not in rendered_custom
    assert rendered_custom.lower().count("explanation keyword argument") == 1

    bundle_generic = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=robot_without_explanation,
    )
    rendered_generic = bundle_generic.render("system", variables=vars_on)
    assert "Action explanation" in rendered_generic
    assert (
        rendered_generic.lower().replace("`", "").count("explanation keyword argument")
        == 1
    )


def test_stateless_api_reference_renders_robo_and_data_tools():
    @tool
    def move_pose(xyz: list[float]) -> ToolResult:
        """Move end-effector to xyz."""
        return ToolResult()

    @tool(readonly=True)
    def data_state() -> ToolResult:
        """Read current cached state."""
        return ToolResult()

    @tool(readonly=True)
    def data_read(ref: str) -> ToolResult:
        """Read an observation array by ref."""
        return ToolResult()

    ref = stateless_code_api_reference(
        [move_pose],
        [data_state, data_read],
    )
    assert "### robo.move_pose(**arguments)" in ref
    assert "### data.state()" in ref
    assert "### data.read(ref)" in ref
    assert "does not consume the per-cell action-call budget" in ref
    assert "### returns" in ref
    assert "completed is not proof of possession or task success" in ref
    assert "A surface point is not a grasp pose." in ref
    assert "Never replay an interrupted cell." in ref


def test_adapt_stateless_system_prompt_for_codex_and_qwen():
    base = "Use `python(code=...)` to submit a cell."
    codex_text = adapt_stateless_system_prompt(
        base, transport="codex", model="gpt-6-astra"
    )
    assert "`tools.mcp__rpent__python(code=...)`" in codex_text

    qwen_text = adapt_stateless_system_prompt(
        base, transport="api", model="Qwen3.5-27B-student"
    )
    assert "`python(code=...)`" in qwen_text
    assert QWEN_PYTHON_FORMAT.strip() in qwen_text

    other_api = adapt_stateless_system_prompt(base, transport="api", model="gpt-5")
    assert other_api == base

    # API transport normalizes Codex MCP spelling back to python(code=...).
    mcp_text = "Call tools.mcp__rpent__python(code=...) to submit."
    norm_api = adapt_stateless_system_prompt(mcp_text, transport="api", model="gpt-5")
    assert norm_api == "Call python(code=...) to submit."


def test_stateless_core_modules_contain_zero_robot_names():
    repo_root = Path(__file__).resolve().parents[4]
    forbidden = ("libero", "vlabench", "robotwin", "robocasa", "robopaint")
    paths = [
        repo_root / "rpent" / "prompt" / "stateless_code.py",
        repo_root / "rpent" / "cli" / "stateless.py",
        *sorted((repo_root / "rpent" / "stateless").glob("*.py")),
    ]
    assert len(paths) >= 7
    for path in paths:
        lower = path.read_text(encoding="utf-8").lower()
        for name in forbidden:
            assert name not in lower, f"robot name {name!r} leaked into {path}"
