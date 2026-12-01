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

"""Verify SciPy and NumPy read-only nono grants in the isolated Python worker."""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from rpent.code_policy import sandbox
from rpent.code_policy.runtime import CodeSession


def test_worker_command_exposes_scipy_when_installed_and_skips_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "nono", lambda: "/usr/local/bin/nono")

    scratch_with = tmp_path / "with_scipy" / "scratch"
    scratch_with.mkdir(parents=True)
    scipy_spec = importlib.util.find_spec("scipy")
    if scipy_spec is not None and scipy_spec.origin is not None:
        cmd, _ = sandbox.worker_command(scratch_with)
        manifest = json.loads(
            (scratch_with.parent / "nono.json").read_text(encoding="utf-8")
        )
        grant_paths = {
            grant["path"]: grant["access"] for grant in manifest["filesystem"]["grants"]
        }
        assert (scratch_with.parent / "packages" / "numpy").is_symlink()
        assert (scratch_with.parent / "packages" / "scipy").is_symlink()
        scipy_origin = Path(scipy_spec.origin)
        assert grant_paths[str(scipy_origin.parent.resolve())] == "read"
        assert grant_paths[str(scipy_origin.resolve().parent)] == "read"
        scipy_libs = scipy_origin.parent.parent / "scipy.libs"
        if scipy_libs.is_dir():
            assert (scratch_with.parent / "packages" / "scipy.libs").is_symlink()
            assert grant_paths[str(scipy_libs.resolve())] == "read"
        assert "-s" in cmd
        assert "-S" in cmd
        assert manifest["network"]["mode"] == "blocked"

    real_find_spec = importlib.util.find_spec

    def _without_scipy(name: str, package: str | None = None):
        if name == "scipy":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(sandbox.importlib.util, "find_spec", _without_scipy)
    scratch_without = tmp_path / "without_scipy" / "scratch"
    scratch_without.mkdir(parents=True)
    sandbox.worker_command(scratch_without)
    assert (scratch_without.parent / "packages" / "numpy").is_symlink()
    assert not (scratch_without.parent / "packages" / "scipy").exists()


def test_worker_imports_scipy_rotation_under_nono_while_blocking_host_and_network(
    tmp_path: Path,
) -> None:
    if importlib.util.find_spec("scipy") is None:
        pytest.skip("scipy not installed in this test environment")

    host_secret = tmp_path / "host-secret.txt"
    host_secret.write_text("top-secret-token", encoding="utf-8")
    workspace = tmp_path / "worker_ws"
    workspace.mkdir()

    session = CodeSession(
        tools=[],
        dispatch=lambda name, args: {},
        workspace=workspace,
    )
    try:
        res = session.execute(
            "import numpy as np\n"
            "from scipy.spatial.transform import Rotation\n"
            "rot = Rotation.from_quat([0.0, 0.0, 0.0, 1.0])\n"
            "mat = rot.as_matrix()\n"
            "print(mat.shape, round(float(np.trace(mat)), 6))\n",
            timeout_s=15.0,
        )
        assert res["exception"] is None, res
        assert res["stdout"].strip() == "(3, 3) 3.0"

        # Repo imports remain blocked under -s -S.
        blocked_import = session.execute("import rpent\n", timeout_s=10.0)
        assert blocked_import["exception"] is not None
        assert blocked_import["exception"]["type"] == "ModuleNotFoundError"

        # Host files outside nono grants are denied by Landlock.
        blocked_read = session.execute(
            f"open({str(host_secret)!r}, encoding='utf-8').read()\n",
            timeout_s=10.0,
        )
        assert blocked_read["exception"] is not None
        assert blocked_read["exception"]["type"] == "PermissionError"

        # Network sockets are denied by nono + seccomp.
        with socket.create_server(("127.0.0.1", 0)) as listener:
            addr = listener.getsockname()
            blocked_net = session.execute(
                "import socket\n"
                f"socket.create_connection({addr!r}, timeout=1).close()\n",
                timeout_s=10.0,
            )
        assert blocked_net["exception"] is not None
        assert blocked_net["exception"]["type"] in ("PermissionError", "OSError")
    finally:
        session.close()
