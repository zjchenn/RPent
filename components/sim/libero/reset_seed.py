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


def seed_legacy_rngs(seed: int | np.integer) -> None:
    """Seed both Python's ``random`` and NumPy's legacy ``np.random`` singletons."""
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("LIBERO reset needs an unsigned 32-bit seed")
    int_seed = int(seed)
    random.seed(int_seed)
    np.random.seed(int_seed)


class SeededWorker:
    """Thin proxy around a worker-side LIBERO env that re-seeds legacy RNGs on ``seed()``."""

    def __init__(self, wrapped: Any) -> None:
        self.wrapped = wrapped

    def __getattr__(self, key: str) -> Any:
        return getattr(self.wrapped, key)

    def seed(self, seed: int | np.integer) -> Any:
        seed_legacy_rngs(seed)
        return self.wrapped.seed(seed)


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
                    return SeededWorker(factory())

                result.append(wrapped)
            return result

    return DeterministicLiberoEnv


__all__ = [
    "RESET_PROTOCOL",
    "SeededWorker",
    "deterministic_libero_class",
    "seed_legacy_rngs",
]
