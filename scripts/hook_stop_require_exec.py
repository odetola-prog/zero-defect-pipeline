#!/usr/bin/env python3
"""Stop hook requiring at least one real run_command execution before stopping.

Checks `continuationActive` and `executionNum` to avoid infinite continuation loops.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def allow_stop() -> None:
    print(json.dumps({"decision": "stop"}))
    raise SystemExit(0)


def force_continue(reason: str) -> None:
    print(json.dumps({"decision": "continue", "reason": reason}))
    raise SystemExit(0)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        allow_stop()

    # Guard against infinite continuation loops or non-normal stops
    if payload.get("continuationActive") or int(payload.get("executionNum", 0)) >= 2:
        allow_stop()
    if payload.get("terminationReason") not in (None, "", "NO_TOOL_CALL"):
        allow_stop()
    if not payload.get("fullyIdle", True):
        allow_stop()
    if str(payload.get("agentName") or "") == "zdp-baseline-probe":
        allow_stop()

    cwd = Path(payload.get("cwd") or os.getcwd()).resolve()
    log_path = Path(
        os.environ.get("ZDP_HOOK_AUDIT_LOG") or (cwd / ".zdp_hook_audit.jsonl")
    )

    conv_id = str(payload.get("conversationId") or "")
    run_cmd_count = 0
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("tool_name") == "run_command":
                    if not conv_id or rec.get("conversation_id") == conv_id:
                        run_cmd_count += 1
            except json.JSONDecodeError:
                continue

    if run_cmd_count == 0:
        force_continue(
            "EXECUTION GATE BLOCK: Zero `run_command` executions were recorded in the host "
            "audit log. You must autonomously run every code block, script, and test from "
            "scratch inside `scratch/` and verify actual outputs before finishing."
        )

    allow_stop()


if __name__ == "__main__":
    main()
