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

"""Offline unit tests for LIBERO deterministic reset seed wrapper (P0-4)."""

from __future__ import annotations

import ast
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.sim.libero.reset_seed import (
    RESET_PROTOCOL,
    SeededWorker,
    deterministic_libero_class,
    seed_legacy_rngs,
)


def test_seed_legacy_rngs_reproduces_python_and_numpy_singletons():
    seed_legacy_rngs(12345)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5).tolist()

    # Perturb both singletons before re-seeding.
    random.seed(999)
    np.random.seed(999)
    _ = random.random(), np.random.rand(3)

    seed_legacy_rngs(np.int64(12345))
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5).tolist()

    assert py_a == py_b
    assert np_a == np_b


@pytest.mark.parametrize("bad_seed", [-1, 2**32, True, False, 1.5, "0", None])
def test_seed_legacy_rngs_rejects_invalid_seeds(bad_seed: Any):
    with pytest.raises(ValueError, match="unsigned 32-bit seed"):
        seed_legacy_rngs(bad_seed)


def test_seeded_worker_seeds_legacy_rngs_and_delegates_attributes():
    class _InnerEnv:
        def __init__(self) -> None:
            self.tag = "libero_inner"
            self.seed_calls: list[tuple[int, float, float]] = []

        def seed(self, s: int) -> str:
            # Observe singleton state immediately after SeededWorker seeds them.
            self.seed_calls.append((s, random.random(), float(np.random.rand())))
            return f"seeded:{s}"

    inner = _InnerEnv()
    worker = SeededWorker(inner)
    assert worker.tag == "libero_inner"

    assert worker.seed(7) == "seeded:7"
    # Perturb and call seed(7) again: inner must observe identical RNG draws.
    random.seed(777)
    np.random.seed(777)
    assert worker.seed(7) == "seeded:7"
    assert inner.seed_calls[0] == inner.seed_calls[1]


def test_deterministic_libero_class_wraps_factory_and_enforces_single_eval_guard():
    draws: list[tuple[float, float]] = []

    class _BaseLiberoEnv:
        def __init__(
            self,
            *,
            num_envs: int = 1,
            specific_reset_id: int | None = 0,
            is_eval: bool = True,
            seed: int = 42,
        ) -> None:
            self.num_envs = num_envs
            self.specific_reset_id = specific_reset_id
            self.cfg = SimpleNamespace(is_eval=is_eval)
            self.seed = seed

        def get_env_fns(self) -> list[Any]:
            def _make() -> Any:
                draws.append((random.random(), float(np.random.rand())))
                return SimpleNamespace(seed=lambda s: s)

            return [_make]

    Wrapped = deterministic_libero_class(_BaseLiberoEnv)
    assert Wrapped.rpent_reset_protocol == RESET_PROTOCOL

    # Single fixed eval env: factory reseeds legacy singletons before construction.
    env = Wrapped(num_envs=1, specific_reset_id=0, is_eval=True, seed=42)
    fns = env.get_env_fns()
    assert len(fns) == 1

    random.seed(111)
    np.random.seed(111)
    w1 = fns[0]()
    assert isinstance(w1, SeededWorker)

    random.seed(222)
    np.random.seed(222)
    w2 = fns[0]()
    assert isinstance(w2, SeededWorker)
    assert draws[0] == draws[1]

    # Guard checks reject multi-env, unpinned reset id, or non-eval configs.
    for kwargs in (
        {"num_envs": 2, "specific_reset_id": 0, "is_eval": True},
        {"num_envs": 1, "specific_reset_id": None, "is_eval": True},
        {"num_envs": 1, "specific_reset_id": 0, "is_eval": False},
    ):
        bad = Wrapped(**kwargs)
        with pytest.raises(ValueError, match="fixed evaluation worker"):
            bad.get_env_fns()


def test_seed_env_generators_rebinds_robosuite15_sampler_rngs():
    """Robosuite 1.5 placement samplers keep independent np.random.Generator instances."""
    child_a = SimpleNamespace(rng=np.random.default_rng())
    child_b = SimpleNamespace(rng=np.random.default_rng())
    composite = SimpleNamespace(
        rng=np.random.default_rng(),
        samplers={"cabinet": child_a, "rack": child_b},
    )
    cond = SimpleNamespace(rng=np.random.default_rng())
    inner = SimpleNamespace(
        rng=np.random.default_rng(),
        placement_initializer=composite,
        conditional_placement_initializer=cond,
        conditional_placement_on_objects_initializer=None,
        object_property_initializers=[SimpleNamespace(rng=np.random.default_rng())],
    )

    class _FakeRobosuite15ControlEnv:
        def __init__(self, env: Any) -> None:
            self.env = env

        def seed(self, seed: int) -> None:
            # Mirrors liberopro ControlEnv.seed: only replaces inner.rng.
            self.env.rng = np.random.default_rng(seed)

    worker = SeededWorker(_FakeRobosuite15ControlEnv(inner))
    worker.seed(0)
    sample1 = (
        float(child_a.rng.uniform(0.0, 1.0)),
        float(child_b.rng.uniform(0.0, 1.0)),
        float(cond.rng.uniform(0.0, 1.0)),
    )
    # Advance generators arbitrarily, then re-seed with 0.
    _ = [child_a.rng.uniform() for _ in range(10)]
    worker.seed(0)
    sample2 = (
        float(child_a.rng.uniform(0.0, 1.0)),
        float(child_b.rng.uniform(0.0, 1.0)),
        float(cond.rng.uniform(0.0, 1.0)),
    )
    assert sample1 == sample2


def test_reset_seed_module_has_no_robots_imports():
    """Enforce #370 one-way boundary: components/sim must never import robots.*."""
    path = (
        Path(__file__).resolve().parents[4]
        / "components"
        / "sim"
        / "libero"
        / "reset_seed.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("robots")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("robots")
