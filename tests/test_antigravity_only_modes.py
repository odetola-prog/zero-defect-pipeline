"""Tests for Antigravity-only execution modes (`--mode agy-cli`, custom agents, and `/run-workflow`)."""

from __future__ import annotations

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

from orchestrator.agy_cli_driver import (
    build_agy_cli_command,
    load_cli_hook_audit_ledger,
    stage_cli_customizations,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_PIPELINE_AGENTS = {
    "zdp-author",
    "zdp-peer-reviewer",
    "zdp-lead-reviewer",
    "zdp-head-reviewer",
    "zdp-supervisor-reviewer",
    "zdp-superintendent",
    "zdp-chief-judge",
    "zdp-litmus-auditor",
    "zdp-output-agent",
}
EXPECTED_AGENTS = CORE_PIPELINE_AGENTS | {
    "zdp-external-reviewer",
    "zdp-feedback-arbiter",
    "zdp-kpi-auditor",
    "zdp-repo-scout",
    "zdp-baseline-probe",
    "zdp-stump-grader",
}
EXPECTED_WORKFLOWS = {
    "csat_scout_workflow.py",
    "zero_defect_workflow.py",
    "external_review_workflow.py",
    "human_feedback_workflow.py",
    "clean_slate_kpi_audit.py",
    "manage_workspace_workflow.py",
}
VALID_TOOL_NAMES = {"read_file", "write_file", "edit_file", "run_command", "send_message"}


class TestAntigravityOnlyModes(unittest.TestCase):
    def test_agy_cli_command_flags_and_cleanroom_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            schema_file = tmp_path / "verdict.schema.json"
            schema_file.write_text('{"type": "object"}\n', encoding="utf-8")

            # Account-default model (no --model flag) + effort + sandbox
            cmd = build_agy_cli_command(
                prompt="Audit candidate/",
                schema_path=schema_file,
                model=None,
                effort="max",
                disable_slash_commands=True,
                timeout_seconds=600,
            )
            self.assertEqual(cmd[0], "agy")
            self.assertIn("--sandbox", cmd)
            self.assertIn("--disable-slash-commands", cmd)
            self.assertIn("--json-schema", cmd)
            self.assertNotIn("--model", cmd)
            self.assertIn("--effort", cmd)

            # Blind staging omits universal rules and verification skill
            blind_ws = tmp_path / "blind_ws"
            blind_ws.mkdir()
            stage_cli_customizations(
                repo_root=REPO_ROOT,
                stage_workspace=blind_ws,
                include_protocol_skill=False,
                include_universal_rules=False,
            )
            self.assertTrue((blind_ws / ".agents" / "hooks.json").exists())
            self.assertTrue((blind_ws / "scripts" / "hook_pre_tool_guard.py").exists())
            self.assertFalse((blind_ws / ".agents" / "rules").exists())
            self.assertFalse((blind_ws / ".agents" / "skills").exists())

            # Hook JSONL audit ledger reconstruction
            audit_jsonl = tmp_path / "audit.jsonl"
            audit_jsonl.write_text(
                json.dumps(
                    {
                        "timestamp": 123.4,
                        "tool_call_id": "cli-cmd-01",
                        "tool_name": "run_command",
                        "command_line": "python3 -m unittest",
                        "exit_code": 0,
                        "result_sha256": "abc",
                        "result_excerpt": "OK",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ledger = load_cli_hook_audit_ledger(
                role="peer_reviewer",
                audit_jsonl=audit_jsonl,
                writable_roots=[tmp_path],
            )
            self.assertIn("cli-cmd-01", ledger.commands)
            self.assertEqual(ledger.commands["cli-cmd-01"].exit_code, 0)

    def test_all_custom_subagents_have_valid_frontmatter(self) -> None:
        agents_dir = REPO_ROOT / ".agents" / "agents"
        discovered = {p.stem for p in agents_dir.glob("*.md")}
        self.assertEqual(discovered, EXPECTED_AGENTS)

        for name in EXPECTED_AGENTS:
            text = (agents_dir / f"{name}.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"{name}.md missing YAML frontmatter")
            parts = text.split("---\n", 2)
            self.assertEqual(len(parts), 3, f"{name}.md malformed frontmatter delimiter")
            fm = parts[1]
            self.assertIn(f"name: {name}", fm)
            self.assertIn("subagent: true", fm)
            self.assertIn("commandExecutionPolicy: sandbox", fm)
            for tool in re.findall(r"^\s*-\s+([a-z_]+)\s*$", fm, flags=re.MULTILINE):
                self.assertIn(tool, VALID_TOOL_NAMES, f"Invalid tool '{tool}' in {name}.md")

        # Both blind clean-room auditors must NOT mention prior reviewers, tiers, or Chief Judge
        for blind_agent in ("zdp-litmus-auditor.md", "zdp-kpi-auditor.md"):
            blind_text = (agents_dir / blind_agent).read_text(encoding="utf-8").lower()
            for forbidden in ("chief judge", "peer reviewer", "tier 8", "6 prior", "revision"):
                self.assertNotIn(forbidden, blind_text, f"{blind_agent} leaked '{forbidden}'")

    def test_all_dynamic_workflows_satisfy_antigravity_ast_rules(self) -> None:
        wf_dir = REPO_ROOT / "workflows"
        discovered_wfs = {p.name for p in wf_dir.glob("*.py")}
        self.assertEqual(discovered_wfs, EXPECTED_WORKFLOWS)

        for wf_name in sorted(EXPECTED_WORKFLOWS):
            wf_path = wf_dir / wf_name
            source = wf_path.read_text(encoding="utf-8")

            # 1. Must compile with top-level await enabled (Antigravity /run-workflow rule)
            tree = compile(
                source, str(wf_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT | ast.PyCF_ONLY_AST
            )
            self.assertIsInstance(tree, ast.Module)

            # 2. Must NOT contain top-level return
            for stmt in tree.body:
                self.assertNotIsInstance(
                    stmt, ast.Return, f"Top-level return disallowed in {wf_name}"
                )

            # 3. Must NOT contain print(...) or yield/yield from anywhere
            for node in ast.walk(tree):
                self.assertNotIsInstance(
                    node, (ast.Yield, ast.YieldFrom), f"yield disallowed in {wf_name}"
                )
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotEqual(node.func.id, "print", f"print() disallowed in {wf_name}")
                    elif isinstance(node.func, ast.Attribute):
                        self.assertNotEqual(
                            node.func.attr, "print", f"builtins.print() disallowed in {wf_name}"
                        )

            # 4. Every custom type_name referenced in workflow exists in .agents/agents/
            referenced_types = set(re.findall(r'type_name="(zdp-[a-z-]+)"', source)) | set(
                re.findall(r'"(zdp-[a-z-]+)"', source)
            )
            self.assertTrue(
                referenced_types.issubset(EXPECTED_AGENTS),
                f"{wf_name} references unknown agent(s): {referenced_types - EXPECTED_AGENTS}",
            )
            if wf_name == "zero_defect_workflow.py":
                self.assertEqual(referenced_types, CORE_PIPELINE_AGENTS)


if __name__ == "__main__":
    unittest.main()
