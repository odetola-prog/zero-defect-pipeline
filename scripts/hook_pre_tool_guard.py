#!/usr/bin/env python3
"""Fail-closed PreToolUse hook for Antigravity CLI/App sessions.

Note: Workspace hooks.json handlers fail open on non-zero exit or invalid JSON.
This script catches all exceptions and always exits 0 with explicit JSON.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))
    raise SystemExit(0)


def allow() -> None:
    print(json.dumps({"decision": "allow"}))
    raise SystemExit(0)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        deny(f"PreToolUse guard fail-closed: invalid hook input JSON ({exc}).")

    tool_call = payload.get("toolCall") or {}
    tool_name = tool_call.get("name", "")
    args = tool_call.get("args") or {}
    cwd = Path(payload.get("cwd") or os.getcwd()).resolve()

    # 1. Block sandbox bypass unconditionally
    if tool_name == "run_command":
        if bool(args.get("BypassSandbox")):
            deny("Unsandboxed command execution (BypassSandbox=true) is prohibited.")
        cmd = str(args.get("CommandLine") or "")
        forbidden_tokens = ("sudo ", "rm -rf /", "chmod +w candidate")
        for token in forbidden_tokens:
            if token in cmd:
                deny(f"Command blocked by clean-room policy (matched '{token}').")
        allow()

    # 2. Enforce read-only protection on candidate/, GUIDELINES.md, and TASK.md
    if tool_name in ("write_file", "edit_file"):
        raw_path = args.get("Path") or args.get("TargetFile") or ""
        if not raw_path:
            deny("PreToolUse guard fail-closed: missing target path on write/edit call.")
        target = Path(raw_path)
        if not target.is_absolute():
            target = cwd / target
        resolved = target.resolve()

        writable_env = os.environ.get("ZDP_WRITABLE_ROOTS", "")
        if writable_env:
            writable_roots = [Path(p).resolve() for p in writable_env.split(os.pathsep) if p]
        elif (cwd / "candidate").is_dir():
            # Isolated per-stage clean-room sandbox: strictly scratch/ only
            writable_roots = [(cwd / "scratch").resolve()]
        else:
            # Antigravity App /run-workflow at repo root: allow runtime outputs only,
            # keeping inputs/, .agents/, scripts/, workflows/, orchestrator/, prompts/ read-only.
            writable_roots = [
                (cwd / "scratch").resolve(),
                (cwd / "runs").resolve(),
                (cwd / "deliverables").resolve(),
                (cwd / "state").resolve(),
                (cwd / "cleanroom_audit").resolve(),
            ]

        if not any(resolved == root or root in resolved.parents for root in writable_roots):
            deny(
                f"Write denied to read-only path '{resolved}'. "
                f"Allowed writable roots: {[str(r) for r in writable_roots]}."
            )

    allow()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # Fail closed on any unexpected error
        deny(f"PreToolUse guard fail-closed on unexpected error: {exc}")
