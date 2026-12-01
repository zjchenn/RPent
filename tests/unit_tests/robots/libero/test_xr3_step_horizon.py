# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for XR3 native horizon & control_steps alignment (Audit V3 + O3)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.sim.libero.contacts import (
    _EpisodeStatusWorker,
    _PadContactConnection,
    unwrap_robosuite_env,
)
from components.sim.libero.env_server import LiberoEnvFacade, build_env_cfg


def test_build_env_cfg_omits_ignore_done_for_native_horizon():
    cfg = build_env_cfg(
        task_suite_name="libero_10_task",
        specific_reset_id=0,
        seed=0,
        max_episode_steps=6000,
    )
    assert cfg.init_params.horizon == 6000
    assert "ignore_done" not in cfg.init_params


def test_episode_status_worker_emits_native_horizon_witness_and_timestep():
    native = SimpleNamespace(
        done=False,
        timestep=15,
        horizon=20,
        ignore_done=False,
        sim=SimpleNamespace(),
    )

    class _Inner:
        def __init__(self) -> None:
            self.env = native

        def step(self, action: Any):
            del action
            native.timestep += 1
            if native.timestep >= native.horizon:
                native.done = True
            return {"robot0_eef_pos": np.zeros(3)}, 0.0, False, {}

    worker = _EpisodeStatusWorker(_Inner())
    assert unwrap_robosuite_env(worker) is native

    # Steps 16..19: not yet at horizon.
    for expected in (16, 17, 18, 19):
        _, _, success, info = worker.step(np.zeros(7))
        assert success is False
        assert info["rpent_horizon_reached"] is False
        assert info["rpent_native_timestep"] == expected
        assert info["rpent_native_horizon"] == 20

    # Step 20: native horizon reached -> rpent_horizon_reached=True even though LIBERO success=False.
    _, _, success, info = worker.step(np.zeros(7))
    assert success is False
    assert info["rpent_horizon_reached"] is True
    assert info["rpent_native_timestep"] == 20
    assert info["rpent_native_horizon"] == 20


def test_facade_truncates_on_native_horizon_and_blocks_post_terminal_steps():
    class _FakeLiberoEnv:
        def __init__(self, horizon: int = 20, settle: int = 15) -> None:
            self.horizon = horizon
            self.settle = settle
            self.timestep = 0
            self.step_calls = 0

        def reset(self):
            self.timestep = self.settle
            return {"robot0_eef_pos": np.zeros((1, 3))}, {}

        def step(self, action):
            del action
            self.step_calls += 1
            self.timestep += 1
            horizon_hit = self.timestep >= self.horizon
            return (
                {"robot0_eef_pos": np.zeros((1, 3))},
                np.array([0.0]),
                np.array([False]),
                np.array([False]),  # RLinf policy counter has not hit 20 yet!
                {
                    "rpent_horizon_reached": np.array([horizon_hit]),
                    "rpent_native_timestep": np.array([self.timestep]),
                    "rpent_native_horizon": np.array([self.horizon]),
                },
            )

    fake_env = _FakeLiberoEnv(horizon=20, settle=15)
    facade = LiberoEnvFacade(fake_env, meta={"suite": "demo", "task": 0, "seed": 0})
    facade.reset()

    # 5 policy steps (15 + 5 = 20) hit native horizon and set trunc=True.
    obs_list, rewards, terms, truncs, infos = facade.chunk_step(
        np.zeros((10, 7)), return_all_frames=True
    )
    assert len(obs_list) == 5
    assert len(rewards) == 5
    assert not bool(np.asarray(terms).any())
    assert list(np.asarray(truncs, dtype=bool)) == [False, False, False, False, True]
    assert fake_env.step_calls == 5
    assert infos[-1]["rpent_native_timestep"][0] == 20

    # Stepping after terminal raises cleanly instead of hitting robosuite error.
    with pytest.raises(RuntimeError, match="episode_terminal"):
        facade.step(np.zeros(7))

    # Reset clears terminal lock.
    facade.reset()
    _, _, term, trunc, _ = facade.step(np.zeros(7))
    assert not bool(term)
    assert not bool(trunc)


def test_pad_contact_connection_reports_native_control_steps_and_horizon(monkeypatch):
    sent: list[Any] = []
    commands = iter([("rpent_pad_contacts", None), ("reset", None)])

    class _Pipe:
        def recv(self):
            return next(commands)

        def send(self, payload):
            sent.append(payload)

    native = SimpleNamespace(sim=SimpleNamespace(), timestep=15, horizon=6000)
    monkeypatch.setattr(
        "components.sim.libero.contacts.read_pad_contacts",
        lambda sim, ns: {
            "schema_version": "rpent.pad_contacts.v1",
            "contacts": {"left": [], "right": []},
        },
    )
    conn = _PadContactConnection(_Pipe())
    conn.set_env(SimpleNamespace(env=native))
    cmd, data = conn.recv()
    assert (cmd, data) == ("reset", None)
    assert len(sent) == 1
    assert sent[0]["control_steps"] == 15
    assert sent[0]["native_horizon"] == 6000


def test_xr3_toolkit_initializes_and_syncs_control_steps_from_native_timestep(
    tmp_path,
):
    from tests.unit_tests.robots.libero.test_xr3_surface import (
        FakeLiberoEnv,
        _make_toolkit,
    )

    class _SettledEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self._native_timestep = 0

        def reset(self):
            self._native_timestep = 15
            return super().reset()

        def step(self, action: np.ndarray):
            self._native_timestep += 1
            return super().step(action)

        def get_pad_contacts(self) -> dict[str, Any]:
            return {
                "schema_version": "rpent.pad_contacts.v1",
                "contacts": {"left": [], "right": []},
                "control_steps": self._native_timestep,
                "native_horizon": 6000,
            }

    tk, _ = _make_toolkit(tmp_path, env=_SettledEnv(image_size=16), image_size=16)
    init_state = tk.execute_tool("data_state", {}).data
    assert init_state["robot"]["control_steps"] == 15
    assert init_state["robot"]["contact"]["control_steps"] == 15

    res = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 4})
    assert res.data["state"]["robot"]["control_steps"] == 19
    assert res.data["state"]["robot"]["contact"]["control_steps"] == 19
