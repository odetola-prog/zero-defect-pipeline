"""Workspace staging, SHA-256 tree integrity, read-only freezing, and clean-room helpers."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from schemas.contracts import RegressionCheck


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(directory: Path) -> str:
    """Computes a deterministic SHA-256 digest over all non-cache files in a directory."""
    h = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        rel = path.relative_to(directory)
        if any(part == "__pycache__" or part.startswith(".pytest") for part in rel.parts):
            continue
        if path.is_file():
            h.update(rel.as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(sha256_file(path).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def freeze_directory_ro(directory: Path) -> None:
    """Marks all files and directories under `directory` read-only (0444/0555)."""
    # Files first, then directories bottom-up so traversal succeeds
    for root, dirs, files in os.walk(directory, topdown=False):
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            os.chmod(fpath, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for dname in dirs:
            dpath = root_path / dname
            os.chmod(
                dpath,
                stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH,
            )
    os.chmod(
        directory,
        stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH,
    )


def unfreeze_directory(directory: Path) -> None:
    """Restores owner write permission top-down so cleanup or archiving can proceed."""
    if not directory.exists():
        return
    for root, dirs, files in os.walk(directory, topdown=True):
        root_path = Path(root)
        os.chmod(root_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)
        for dname in dirs:
            os.chmod(root_path / dname, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)
        for fname in files:
            os.chmod(root_path / fname, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP)


@dataclass
class StageSandbox:
    workspace: Path
    candidate_dir: Path
    scratch_dir: Path
    guidelines_file: Path
    task_file: Path
    candidate_sha256: str


def prepare_stage_sandbox(
    sandbox_root: Path,
    guidelines_path: Path,
    task_path: Path,
    candidate_src_dir: Path,
    freeze_candidate: bool = True,
) -> StageSandbox:
    """Creates a brand-new isolated per-stage sandbox with RO candidate and RW scratch."""
    if sandbox_root.exists():
        unfreeze_directory(sandbox_root)
        shutil.rmtree(sandbox_root)

    sandbox_root.mkdir(parents=True, exist_ok=True)
    guidelines_dst = sandbox_root / "GUIDELINES.md"
    task_dst = sandbox_root / "TASK.md"
    candidate_dst = sandbox_root / "candidate"
    scratch_dst = sandbox_root / "scratch"

    shutil.copy2(guidelines_path, guidelines_dst)
    shutil.copy2(task_path, task_dst)
    shutil.copytree(candidate_src_dir, candidate_dst)
    scratch_dst.mkdir()

    expected_sha = sha256_tree(candidate_dst)

    if freeze_candidate:
        os.chmod(guidelines_dst, 0o444)
        os.chmod(task_dst, 0o444)
        freeze_directory_ro(candidate_dst)

    return StageSandbox(
        workspace=sandbox_root,
        candidate_dir=candidate_dst,
        scratch_dir=scratch_dst,
        guidelines_file=guidelines_dst,
        task_file=task_dst,
        candidate_sha256=expected_sha,
    )


def verify_tree_immutable(candidate_dir: Path, expected_sha256: str) -> tuple[bool, str]:
    actual = sha256_tree(candidate_dir)
    return actual == expected_sha256, actual


def build_minimal_clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Produces a stripped environment preventing accidental host secret/state leakage."""
    keep = {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    if extra:
        env.update(extra)
    return env


def build_docker_cleanroom_command(
    workspace_host_dir: Path,
    inner_command: list[str],
    image: str = "python:3.12-slim",
    allow_network: bool = False,
) -> list[str]:
    """Constructs a hardened ephemeral Docker invocation for zero-leakage clean-room runs."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "--cpus=2",
        "--memory=2g",
        "--pids-limit=128",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
    ]
    if not allow_network:
        cmd.append("--network=none")
    cmd.extend(
        [
            "-v",
            f"{workspace_host_dir.resolve()}/candidate:/work/candidate:ro",
            "-v",
            f"{workspace_host_dir.resolve()}/GUIDELINES.md:/work/GUIDELINES.md:ro",
            "-v",
            f"{workspace_host_dir.resolve()}/TASK.md:/work/TASK.md:ro",
            "-v",
            f"{workspace_host_dir.resolve()}/scratch:/work/scratch:rw",
            "-w",
            "/work",
            image,
            *inner_command,
        ]
    )
    return cmd


def run_regression_suite(
    checks: list[RegressionCheck],
    sandbox: StageSandbox,
    timeout_seconds: float = 120.0,
) -> list[dict]:
    """Runs all accumulated regression checks against a fresh candidate sandbox."""
    failures: list[dict] = []
    env = build_minimal_clean_env({"PYTHONPATH": str(sandbox.candidate_dir.resolve())})
    for check in checks:
        proc = subprocess.run(
            check.repro_command,
            shell=True,
            cwd=str(sandbox.workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != check.expected_exit_code:
            failures.append(
                {
                    "defect_id": check.defect_id,
                    "command": check.repro_command,
                    "expected_exit_code": check.expected_exit_code,
                    "actual_exit_code": proc.returncode,
                    "stdout": proc.stdout[:500],
                    "stderr": proc.stderr[:500],
                }
            )
    return failures
