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

"""Opt-in reproducible reset for LIBERO's legacy placement RNGs.

The robosuite 1.5 compatibility wrapper reseeds ``env.rng``, but LIBERO's region
samplers still consume the process-local ``np.random`` singleton. Fixed ``qpos``
init-states do not restore fixture body transforms. Seeding both Python's
``random`` and ``np.random`` singletons inside the owned worker process restores
bit-exact reproducibility without modifying installed packages or importing
``robots.*`` (preserving the ``#370`` one-way component boundary).

Ported directly from XR3-V3 ``rpent_xr/runtime/robots/libero/reset_seed.py``.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

RESET_PROTOCOL = "libero_worker_python_numpy_seed_v1"


def _validate_seed(seed: int | np.integer) -> int:
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("LIBERO reset needs an unsigned 32-bit seed")
    return int(seed)


def seed_legacy_rngs(seed: int | np.integer) -> None:
    """Seed both Python's ``random`` and NumPy's legacy ``np.random`` singletons."""
    int_seed = _validate_seed(seed)
    random.seed(int_seed)
    np.random.seed(int_seed)


def seed_env_generators(env: Any, seed: int | np.integer) -> None:
    """Deterministically rebind robosuite 1.5 ``np.random.Generator`` sampler RNGs.

    In ``robosuite 1.5`` / ``rpent-liberopro``, ``ControlEnv.seed()`` replaces
    ``env.env.rng`` but leaves ``placement_initializer`` and its child
    ``UniformRandomSampler`` objects holding unseeded ``np.random.default_rng()``
    generators created with OS entropy at ``__init__`` time. Fixed ``qpos``
    init-states do not restore fixture body poses, so rebinding those sampler
    generators is required alongside ``seed_legacy_rngs`` for bit-exact resets.
    """
    int_seed = _validate_seed(seed)
    inner = getattr(env, "env", env)
    rng = np.random.default_rng(int_seed)
    if isinstance(getattr(inner, "rng", None), np.random.Generator):
        inner.rng = rng

    seen: set[int] = set()

    def _rebind(obj: Any) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(getattr(obj, "rng", None), np.random.Generator):
            obj.rng = rng
        samplers = getattr(obj, "samplers", None)
        if isinstance(samplers, dict):
            for child in samplers.values():
                _rebind(child)
        elif isinstance(samplers, (list, tuple)):
            for child in samplers:
                _rebind(child)

    for attr in (
        "placement_initializer",
        "conditional_placement_initializer",
        "conditional_placement_on_objects_initializer",
        "object_property_initializers",
    ):
        val = getattr(inner, attr, None)
        if isinstance(val, (list, tuple)):
            for item in val:
                _rebind(item)
        else:
            _rebind(val)


class SeededWorker:
    """Thin proxy around a worker-side LIBERO env that re-seeds legacy and sampler RNGs."""

    def __init__(self, wrapped: Any) -> None:
        self.wrapped = wrapped

    def __getattr__(self, key: str) -> Any:
        return getattr(self.wrapped, key)

    def seed(self, seed: int | np.integer) -> Any:
        seed_legacy_rngs(seed)
        result = self.wrapped.seed(seed)
        seed_env_generators(self.wrapped, seed)
        return result


def deterministic_libero_class(base_class: type) -> type:
    """Wrap ``LiberoEnv`` so its fixed single-task eval worker seeds legacy RNGs."""

    class DeterministicLiberoEnv(base_class):
        rpent_reset_protocol = RESET_PROTOCOL

        def get_env_fns(self) -> list[Any]:
            # This adapter is for the fixed single-task RPC worker. A task
            # reconfiguration constructs an unwrapped worker upstream.
            if (
                self.num_envs != 1
                or self.specific_reset_id is None
                or not self.cfg.is_eval
            ):
                raise ValueError(
                    "deterministic reset requires one fixed evaluation worker"
                )
            result: list[Any] = []
            for factory in super().get_env_fns():

                def wrapped(factory: Any = factory, seed: int = self.seed) -> Any:
                    seed_legacy_rngs(seed)
                    worker = factory()
                    seed_env_generators(worker, seed)
                    return SeededWorker(worker)

                result.append(wrapped)
            return result

    return DeterministicLiberoEnv


__all__ = [
    "RESET_PROTOCOL",
    "SeededWorker",
    "deterministic_libero_class",
    "seed_env_generators",
    "seed_legacy_rngs",
]
