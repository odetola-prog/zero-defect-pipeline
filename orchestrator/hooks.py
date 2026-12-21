"""Out-of-band execution recorder and write-confinement hooks for Antigravity SDK & dry-run."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXIT_CODE_RE = re.compile(r"exited with code (-?\d+)")


@dataclass
class RecordedCommand:
    call_id: str
    command_line: str
    started_at: float
    finished_at: float | None = None
    exit_code: int | None = None
    output: str = ""
    error: str = ""
    output_sha256: str = ""


@dataclass
class StageAuditLedger:
    """Host-side ground-truth record of every tool execution inside a stage.

    Because this object lives in the Orchestrator process, the LLM cannot forge
    call IDs, commands, or exit codes.
    """

    role: str
    require_code_execution: bool
    writable_roots: list[Path]
    commands: dict[str, RecordedCommand] = field(default_factory=dict)
    seen_tool_calls: set[str] = field(default_factory=set)
    blocked_writes: list[str] = field(default_factory=list)

    def is_write_allowed(self, target_path: str | Path) -> bool:
        resolved = Path(os.path.normpath(str(target_path))).resolve()
        return any(resolved == root or root in resolved.parents for root in self.writable_roots)

    def record_local_command(
        self,
        command: str,
        cwd: Path,
        env: dict[str, str] | None = None,
        timeout_seconds: float = 120.0,
        call_id: str | None = None,
    ) -> RecordedCommand:
        """Executes a command in a clean subprocess and records ground truth in this ledger."""
        cid = call_id or f"cmd-{uuid.uuid4().hex[:12]}"
        self.seen_tool_calls.add(cid)
        started = time.monotonic()
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        finished = time.monotonic()
        combined = proc.stdout
        if proc.stderr:
            combined = f"{combined}\n[stderr]\n{proc.stderr}" if combined else proc.stderr
        rec = RecordedCommand(
            call_id=cid,
            command_line=command,
            started_at=started,
            finished_at=finished,
            exit_code=proc.returncode,
            output=combined,
            error=proc.stderr if proc.returncode != 0 else "",
            output_sha256=hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        )
        self.commands[cid] = rec
        return rec

    def record_local_read(self, file_path: Path, call_id: str | None = None) -> str:
        """Records a file read tool call ID in the ledger (used by dry-run & tests)."""
        cid = call_id or f"read-{uuid.uuid4().hex[:12]}"
        self.seen_tool_calls.add(cid)
        _ = file_path.read_text(encoding="utf-8")
        return cid

    def build_sdk_hooks(self) -> list[Any]:
        """Builds native `google.antigravity.hooks` handlers bound to this host ledger."""
        from google.antigravity import hooks, types

        ledger = self

        # Registering pre_turn creates a shared TurnContext across pre/post tool hooks
        @hooks.pre_turn
        def init_turn(_prompt: types.Content) -> types.HookResult:
            return types.HookResult(allow=True)

        @hooks.pre_tool_call_decide
        def enforce_boundaries_and_record(
            context: hooks.HookContext, call: types.ToolCall
        ) -> types.HookResult:
            if call.id:
                ledger.seen_tool_calls.add(call.id)

            if call.name in ("create_file", "edit_file", "write_file"):
                raw_path = (
                    call.canonical_path
                    or call.args.get("TargetFile")
                    or call.args.get("Path")
                    or call.args.get("AbsolutePath")
                    or ""
                )
                if not raw_path or not ledger.is_write_allowed(raw_path):
                    ledger.blocked_writes.append(str(raw_path))
                    return types.HookResult(
                        allow=False,
                        message=(
                            f"Write denied for role '{ledger.role}': '{raw_path}' is read-only. "
                            f"Write temporary harnesses only inside allowed writable roots."
                        ),
                    )

            if call.name == "run_command" and call.id:
                cmd = str(call.args.get("CommandLine") or call.args.get("command_line") or "")
                ledger.commands[call.id] = RecordedCommand(
                    call_id=call.id,
                    command_line=cmd,
                    started_at=time.monotonic(),
                )
                if context.parent is not None:
                    context.parent.update_state(
                        "cmd_ids", lambda seq: [*seq, call.id], default=[]
                    )
            return types.HookResult(allow=True)

        @hooks.post_tool_call
        def record_tool_result(result: types.ToolResult) -> None:
            if result.name == "run_command" and result.id in ledger.commands:
                rec = ledger.commands[result.id]
                rec.finished_at = time.monotonic()
                text = str(getattr(result, "output", "") or getattr(result, "result", ""))
                rec.output = text
                rec.output_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
                match = EXIT_CODE_RE.search(text)
                rec.exit_code = int(match.group(1)) if match else 0

        @hooks.on_tool_error
        def record_tool_error(err: Exception) -> str | None:
            call_id = getattr(err, "call_id", None)
            if call_id and call_id in ledger.commands:
                rec = ledger.commands[call_id]
                rec.finished_at = time.monotonic()
                rec.error = str(err)
                rec.exit_code = -1
            return None

        @hooks.stop
        def gate_execution_before_stop(args: types.StopArgs) -> types.StopHookResult:
            if (
                ledger.require_code_execution
                and len(ledger.commands) == 0
                and args.continuation_count < 2
                and args.stop_reason == types.StopReason.UNSPECIFIED
                and not args.error_message
            ):
                return types.StopHookResult(
                    decision=types.StopDecision.CONTINUE,
                    reason=(
                        "EXECUTION GATE BLOCK: Zero `run_command` executions were recorded. "
                        "Autonomously execute every code block, script, and test from scratch "
                        "inside `scratch/` and verify actual outputs before finishing."
                    ),
                )
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

        return [
            init_turn,
            enforce_boundaries_and_record,
            record_tool_result,
            record_tool_error,
            gate_execution_before_stop,
        ]
