#!/usr/bin/env python3
"""PostToolUse hook recording ground-truth tool executions to an audit JSONL log."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

EXIT_CODE_RE = re.compile(r"exited with code (-?\d+)")


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        tool_call = payload.get("toolCall") or {}
        tool_name = tool_call.get("name", "")
        args = tool_call.get("args") or {}
        result_text = str(payload.get("result") or "")
        error_text = str(payload.get("error") or "")

        cwd = Path(payload.get("cwd") or os.getcwd()).resolve()
        log_path = Path(
            os.environ.get("ZDP_HOOK_AUDIT_LOG") or (cwd / ".zdp_hook_audit.jsonl")
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)

        exit_code: int | None = None
        if tool_name == "run_command":
            if error_text:
                exit_code = -1
            else:
                match = EXIT_CODE_RE.search(result_text)
                exit_code = int(match.group(1)) if match else 0

        record = {
            "timestamp": time.time(),
            "conversation_id": payload.get("conversationId", ""),
            "step_idx": payload.get("stepIdx"),
            "tool_call_id": tool_call.get("id", ""),
            "tool_name": tool_name,
            "command_line": args.get("CommandLine") if tool_name == "run_command" else None,
            "path": args.get("Path") if tool_name == "read_file" else None,
            "exit_code": exit_code,
            "error": error_text,
            "result_sha256": hashlib.sha256(result_text.encode("utf-8")).hexdigest(),
            "result_excerpt": result_text[:500],
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception:
        # Logging hook leaves tool output intact
        pass

    print("{}")


if __name__ == "__main__":
    main()
