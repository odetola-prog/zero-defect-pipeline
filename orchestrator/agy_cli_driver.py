"""Antigravity-only stage driver using headless `agy -p` (zero API key, zero Python SDK).

Uses the signed-in Antigravity CLI (`agy login`) for every stage with:
- `--output-format json` + `--json-schema <stage>.schema.json`
- `--sandbox` + session-only `--settings` enforcing OS terminal sandboxing
- Isolated per-stage working directories + fail-closed `.agents/hooks.json` audit logging
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from orchestrator.hooks import RecordedCommand, StageAuditLedger
from orchestrator.isolation import build_minimal_clean_env

T = TypeVar("T", bound=BaseModel)


def load_cli_hook_audit_ledger(
    *,
    role: str,
    audit_jsonl: Path,
    writable_roots: list[Path],
    require_code_execution: bool = True,
) -> StageAuditLedger:
    """Reconstructs a host-verified StageAuditLedger from PostToolUse hook JSONL output."""
    ledger = StageAuditLedger(
        role=role,
        require_code_execution=require_code_execution,
        writable_roots=[p.resolve() for p in writable_roots],
    )
    if not audit_jsonl.exists():
        return ledger
    for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid = str(rec.get("tool_call_id") or "")
        if cid:
            ledger.seen_tool_calls.add(cid)
        if rec.get("tool_name") == "run_command" and cid:
            ledger.commands[cid] = RecordedCommand(
                call_id=cid,
                command_line=str(rec.get("command_line") or ""),
                started_at=float(rec.get("timestamp") or 0.0),
                finished_at=float(rec.get("timestamp") or 0.0),
                exit_code=rec.get("exit_code"),
                output=str(rec.get("result_excerpt") or ""),
                error=str(rec.get("error") or ""),
                output_sha256=str(rec.get("result_sha256") or ""),
            )
    return ledger


def build_agy_cli_command(
    *,
    prompt: str,
    schema_path: Path,
    model: str | None = None,
    effort: str | None = None,
    agent_name: str | None = None,
    disable_slash_commands: bool = False,
    timeout_seconds: int = 900,
) -> list[str]:
    """Constructs a hardened headless `agy -p` command using only Antigravity CLI flags."""
    session_settings = json.dumps(
        {
            "enableTerminalSandbox": True,
            "toolPermission": "proceed-in-sandbox",
            "permissions": {
                "deny": ["command(sudo)", "command(rm -rf /)"],
            },
        }
    )

    cmd = [
        "agy",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--json-schema",
        str(schema_path.resolve()),
        "--sandbox",
        "--print-timeout",
        f"{timeout_seconds}s",
        "--settings",
        session_settings,
    ]
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if agent_name:
        cmd.extend(["--agent", agent_name])
    if disable_slash_commands:
        cmd.append("--disable-slash-commands")
    return cmd


def stage_cli_customizations(
    *,
    repo_root: Path,
    stage_workspace: Path,
    include_protocol_skill: bool = True,
    include_universal_rules: bool = True,
) -> None:
    """Installs only the exact Antigravity hooks/skills/rules allowed for this stage workspace.

    For Tier 8 (Blind Litmus), both `include_protocol_skill` and `include_universal_rules`
    must be False so zero pipeline context leaks into the clean-room instance.
    """
    agents_dir = stage_workspace / ".agents"
    agents_dir.mkdir(exist_ok=True)
    shutil.copy2(repo_root / ".agents" / "hooks.json", agents_dir / "hooks.json")

    scripts_dst = stage_workspace / "scripts"
    if not scripts_dst.exists():
        shutil.copytree(repo_root / "scripts", scripts_dst)

    if include_universal_rules:
        rules_dst = agents_dir / "rules"
        rules_dst.mkdir(exist_ok=True)
        shutil.copy2(
            repo_root / ".agents" / "rules" / "universal-standards.md",
            rules_dst / "universal-standards.md",
        )

    if include_protocol_skill:
        skills_dst = agents_dir / "skills" / "verification-protocol"
        if not skills_dst.exists():
            shutil.copytree(
                repo_root / ".agents" / "skills" / "verification-protocol",
                skills_dst,
            )


def run_agy_cli_stage(
    *,
    repo_root: Path,
    role: str,
    full_prompt: str,
    stage_workspace: Path,
    writable_roots: list[Path],
    schema_path: Path,
    response_model: type[T],
    audit_log_path: Path,
    model: str | None = None,
    effort: str | None = "high",
    agent_name: str | None = None,
    require_code_execution: bool = True,
    include_protocol_skill: bool = True,
    include_universal_rules: bool = True,
    disable_slash_commands: bool = False,
    timeout_seconds: int = 900,
) -> tuple[T, StageAuditLedger, dict[str, Any], str]:
    """Executes one isolated pipeline stage via `agy -p` using cached Antigravity credentials."""
    if shutil.which("agy") is None:
        raise RuntimeError(
            "Antigravity CLI (`agy`) was not found on PATH. "
            "Install Antigravity CLI and authenticate once with `agy login`, "
            "or run via Antigravity App `/run-workflow Run workflows/zero_defect_workflow.py`."
        )

    stage_cli_customizations(
        repo_root=repo_root,
        stage_workspace=stage_workspace,
        include_protocol_skill=include_protocol_skill,
        include_universal_rules=include_universal_rules,
    )

    cmd = build_agy_cli_command(
        prompt=full_prompt,
        schema_path=schema_path,
        model=model,
        effort=effort,
        agent_name=agent_name,
        disable_slash_commands=disable_slash_commands,
        timeout_seconds=timeout_seconds,
    )

    # Preserve auth-relevant env vars (HOME/XDG_CONFIG_HOME) for `agy` keyring/session lookup
    env = build_minimal_clean_env(
        {
            "ZDP_WRITABLE_ROOTS": os.pathsep.join(str(p.resolve()) for p in writable_roots),
            "ZDP_HOOK_AUDIT_LOG": str(audit_log_path.resolve()),
            **(
                {"XDG_CONFIG_HOME": os.environ["XDG_CONFIG_HOME"]}
                if "XDG_CONFIG_HOME" in os.environ
                else {}
            ),
        }
    )

    proc = subprocess.run(
        cmd,
        cwd=str(stage_workspace),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds + 30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Antigravity CLI stage '{role}' failed (exit {proc.returncode}): "
            f"{proc.stderr[:1200] or proc.stdout[:1200]}"
        )

    envelope = json.loads(proc.stdout)
    if envelope.get("status") != "SUCCESS" or "structured_output" not in envelope:
        raise RuntimeError(f"Antigravity CLI stage '{role}' returned non-success envelope: {envelope}")

    validated = response_model.model_validate(envelope["structured_output"])
    ledger = load_cli_hook_audit_ledger(
        role=role,
        audit_jsonl=audit_log_path,
        writable_roots=writable_roots,
        require_code_execution=require_code_execution,
    )
    conv_id = str(envelope.get("conversation_id") or f"agy-cli-{role}")
    usage = envelope.get("usage") or {}
    return validated, ledger, usage, conv_id
