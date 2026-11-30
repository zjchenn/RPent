# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Construct the filesystem and process boundary for the Python worker."""

import importlib.util
import os
import pwd
import shutil
import stat
import sys
import sysconfig
from pathlib import Path
from typing import Any

UNSAFE_NO_BWRAP_ENV = "RPENT_CODE_POLICY_UNSAFE_NO_BWRAP"


def unsandboxed_enabled() -> bool:
    """Return whether the explicit local no-bwrap experiment override is enabled."""
    return os.environ.get(UNSAFE_NO_BWRAP_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def bubblewrap() -> str:
    """Return the executable required for Code-as-Policy on Linux."""
    executable = shutil.which("bwrap") if sys.platform == "linux" else None
    if not executable:
        if unsandboxed_enabled():
            return ""
        raise ValueError("--policy-mode code requires Bubblewrap (bwrap) on Linux")
    return executable


def worker_command(scratch: Path) -> list[str]:
    """Mount the selected interpreter and its dependencies read-only."""
    python = Path(sys.executable).resolve()
    # A virtualenv can report its own lib directory as platstdlib.
    library_roots = dict.fromkeys(
        (
            Path(sysconfig.get_path("stdlib")),
            Path(
                sysconfig.get_path(
                    "platstdlib", vars={"platbase": sys.base_exec_prefix}
                )
            ),
        )
    )
    command = [
        bubblewrap(),
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "HOME",
        "/scratch",
        "--setenv",
        "TMPDIR",
        "/scratch",
        "--dev",
        "/dev",
        "--bind",
        str(scratch),
        "/scratch",
        "--chdir",
        "/scratch",
        "--ro-bind",
        str(python),
        str(python),
        "--ro-bind",
        str(Path(__file__).with_name("worker.py")),
        "/worker.py",
    ]
    # Standard Linux loader and libraries. Do not mount system Python packages.
    multiarch = sysconfig.get_config_var("MULTIARCH")
    for lib in (Path("/lib"), Path("/lib64"), Path("/usr/lib"), Path("/usr/lib64")):
        for library in sorted(lib.glob("*.so*")):
            if library.is_file():
                command.extend(("--ro-bind", str(library), str(library)))
        if multiarch and (lib / multiarch).is_dir():
            path = str(lib / multiarch)
            command.extend(("--ro-bind", path, path))

    # Shared CPython installations outside the system library directories.
    soname = sysconfig.get_config_var("INSTSONAME")
    if soname:
        library = Path(sys.base_prefix) / "lib" / soname
        if library.is_file():
            command.extend(("--ro-bind", str(library), str(library)))
            command.extend(("--setenv", "LD_LIBRARY_PATH", str(library.parent)))
    for root in library_roots:
        command.extend(("--ro-bind", str(root), str(root)))
        for name in ("site-packages", "dist-packages"):
            if (root / name).is_dir():
                command.extend(("--tmpfs", str(root / name)))

    # Expose NumPy without inheriting editable source paths or other packages.
    numpy = importlib.util.find_spec("numpy")
    if numpy is not None and numpy.origin is not None:
        package = Path(numpy.origin).parent
        command.extend(("--ro-bind", str(package), "/packages/numpy"))
        if (package.parent / "numpy.libs").is_dir():
            command.extend(
                (
                    "--ro-bind",
                    str(package.parent / "numpy.libs"),
                    "/packages/numpy.libs",
                )
            )
    return [*command, "--", str(python), "-I", "-S", "-u", "/worker.py"]


def _is_other_traversable(path: Path) -> bool:
    """Return True if every ancestor directory allows others to traverse."""
    resolved = path.resolve()
    for ancestor in (resolved.parent, *resolved.parent.parents):
        try:
            mode = ancestor.stat().st_mode
        except OSError:
            return False
        if not (mode & stat.S_IXOTH):
            return False
    return True


def _is_other_readable(path: Path) -> bool:
    """Return True if others can traverse to and read ``path``."""
    try:
        resolved = path.resolve()
        mode = resolved.stat().st_mode
    except OSError:
        return False
    if not _is_other_traversable(resolved):
        return False
    if stat.S_ISDIR(mode):
        return bool(mode & stat.S_IROTH) and bool(mode & stat.S_IXOTH)
    return bool(mode & stat.S_IROTH)


def worker_launch_spec(scratch: Path) -> tuple[list[str], dict[str, Any]]:
    """Return ``(command, popen_kwargs)`` for the code-policy worker process."""
    if not unsandboxed_enabled():
        return worker_command(scratch), {}

    python = Path(sys.executable).resolve()
    runtime_dir = scratch.parent / ".worker_runtime"
    packages_dir = runtime_dir / "packages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    if _is_other_traversable(scratch.parent):
        os.chmod(scratch.parent, 0o755)
    os.chmod(runtime_dir, 0o755)
    os.chmod(packages_dir, 0o755)

    worker_script = runtime_dir / "worker.py"
    shutil.copyfile(Path(__file__).with_name("worker.py"), worker_script)
    os.chmod(worker_script, 0o644)

    check_readable: list[Path] = [python, worker_script]
    numpy = importlib.util.find_spec("numpy")
    if numpy is not None and numpy.origin is not None:
        package = Path(numpy.origin).parent
        check_readable.extend((package, Path(numpy.origin)))
        link = packages_dir / "numpy"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(package)
        numpy_libs = package.parent / "numpy.libs"
        if numpy_libs.is_dir():
            check_readable.append(numpy_libs)
            libs_link = packages_dir / "numpy.libs"
            if libs_link.is_symlink() or libs_link.exists():
                libs_link.unlink()
            libs_link.symlink_to(numpy_libs)

    env: dict[str, str] = {
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "RPENT_WORKER_PACKAGES": str(packages_dir),
    }
    soname = sysconfig.get_config_var("INSTSONAME")
    if soname:
        library = Path(sys.base_prefix) / "lib" / soname
        if library.is_file():
            env["LD_LIBRARY_PATH"] = str(library.parent)
            check_readable.append(library)

    popen_kwargs: dict[str, Any] = {
        "cwd": scratch,
        "env": env,
        "start_new_session": True,
    }
    if os.geteuid() == 0:
        try:
            nobody = pwd.getpwnam("nobody")
        except KeyError:
            nobody = None
        if (
            nobody is not None
            and _is_other_traversable(scratch)
            and all(_is_other_readable(item) for item in check_readable)
        ):
            os.chown(scratch, nobody.pw_uid, nobody.pw_gid)
            os.chmod(scratch, 0o700)
            popen_kwargs["user"] = nobody.pw_uid
            popen_kwargs["group"] = nobody.pw_gid

    return [str(python), "-I", "-S", "-u", str(worker_script)], popen_kwargs
