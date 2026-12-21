"""Unit tests for Run 0 CSAT repo scouting, nominated repos, 2-10 trial parsing, safe task sync, and probe hooks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.manage_tasks import create_task
from scripts.probe_baseline import (
    format_trials_markdown,
    has_real_task_content,
    parse_nominated_repos,
    parse_trials_markdown,
    sync_task_files,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCSATScoutAndMultiTrialProbes(unittest.TestCase):
    def test_parse_trials_handles_nested_fences_comments_and_roundtrip(self) -> None:
        sample = """# AI Studio Multi-Trial Stumping Log — CSAT161

## Trial 1
- **Model:** `Gemini 3.7 Flash`
- **AI Studio Link:** `https://aistudio.google.com/app/prompts?id=abc1`
- **Model Output:**
```text
Your teammate is right — pass precision=HIGHEST:
```python
# Comment line that must NOT truncate the block
out = jax.nn.dot_product_attention(q, k, v, precision=jax.lax.Precision.HIGHEST)
```
That fixes the NaN on v6e!
```

## Trial 2
- **Model:** `Gemini 3.7 Flash`
- **AI Studio Link:** ``
- **Model Output:**
````text
<!-- Paste Trial 2 verbatim Model Output here -->
````

## Trial 3
- **Model:** `Gemini 3.7 Flash`
- **AI Studio Link:** `https://aistudio.google.com/app/prompts?id=abc3`
- **Model Output:**
````text
Wait: you need to transpose axes 1 and 2 because query expects (B, T, N, H).
```python
# Another nested code block
q_t = jnp.swapaxes(q, 1, 2)
```
````
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "AI_STUDIO_TRIALS.md"
            p.write_text(sample, encoding="utf-8")

            trials = parse_trials_markdown(p)
            # Trial 2 is only an HTML comment placeholder -> ignored cleanly
            self.assertEqual([t["trial_num"] for t in trials], [1, 3])
            self.assertEqual(trials[0]["ai_studio_link"], "https://aistudio.google.com/app/prompts?id=abc1")
            self.assertIn("# Comment line that must NOT truncate the block", trials[0]["model_output"])
            self.assertIn("That fixes the NaN on v6e!", trials[0]["model_output"])
            self.assertIn("jnp.swapaxes(q, 1, 2)", trials[1]["model_output"])

            # Round-trip format_trials_markdown -> parse_trials_markdown preserves exact outputs
            rendered = format_trials_markdown("CSAT161", trials, prompt_version=2)
            self.assertIn("````text", rendered)
            p2 = Path(tmp) / "ROUNDTRIP.md"
            p2.write_text(rendered, encoding="utf-8")
            reparsed = parse_trials_markdown(p2)
            self.assertEqual(len(reparsed), 2)
            self.assertEqual(reparsed[0]["model_output"], trials[0]["model_output"])
            self.assertEqual(reparsed[1]["model_output"], trials[1]["model_output"])

    def test_parse_nominated_repos_prioritizes_inline_then_custom_then_catalog(self) -> None:
        md = """# Nominated Repos
## Priority Nominated Repos (Edit Freely)
- `https://github.com/jax-ml/jax` (focus: Pallas)
- `https://github.com/openxla/tokamax` (focus: kernels)

## Custom Nominated Targets (Paste Your Own Repos / Issues / PRs Below)
<!--
- https://github.com/example/commented-out-should-be-ignored
-->
- https://github.com/vllm-project/tpu-inference (focus: RPA v3)
- `https://github.com/jax-ml/jax` (duplicate of catalog, custom should win priority)
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "NOMINATED_REPOS.md"
            p.write_text(md, encoding="utf-8")

            targets = parse_nominated_repos(
                nominated_md_path=p,
                inline_repos="sgl-project/sglang-torchtpu, https://github.com/jax-ml/jax/issues/43085",
            )
            urls = [t["target"] for t in targets]
            origins = [t["origin"] for t in targets]
            self.assertEqual(
                urls,
                [
                    "https://github.com/sgl-project/sglang-torchtpu",
                    "https://github.com/jax-ml/jax/issues/43085",
                    "https://github.com/vllm-project/tpu-inference",
                    "https://github.com/jax-ml/jax",
                    "https://github.com/openxla/tokamax",
                ],
            )
            self.assertEqual(
                origins,
                ["inline", "inline", "custom_nominated", "custom_nominated", "priority_catalog"],
            )
            self.assertFalse(any("commented-out" in u for u in urls))

        # Also verify live repo NOMINATED_REPOS.md parses cleanly with >= 6 default repos
        live_targets = parse_nominated_repos(REPO_ROOT / "profiles" / "csat-authoring" / "NOMINATED_REPOS.md")
        self.assertGreaterEqual(len(live_targets), 6)

    def test_csat_authoring_scaffolding_and_safe_sync_task_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_dir = root / "profiles" / "csat-authoring"
            p_dir.mkdir(parents=True)
            (p_dir / "GUIDELINES.md").write_text("- G-0.1 Rule\n", encoding="utf-8")
            (p_dir / "NOMINATED_REPOS.md").write_text("- https://github.com/jax-ml/jax\n", encoding="utf-8")
            (p_dir / "TASK_TEMPLATE.md").write_text(
                (REPO_ROOT / "profiles" / "csat-authoring" / "TASK_TEMPLATE.md").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            create_task("CSAT161", repo_root=root, profile="csat-authoring")
            task_dir = p_dir / "tasks" / "CSAT161"
            self.assertTrue((task_dir / "TASK.md").is_file())
            self.assertTrue((task_dir / "AI_STUDIO_TRIALS.md").is_file())
            self.assertFalse(has_real_task_content(task_dir / "TASK.md"))

            res = sync_task_files(
                repo_root=root,
                task_id="CSAT161",
                task_md_content="# Task Specification — CSAT161\n- Category: Kernel optimization\nReal prompt text.\n",
                trials_md_content="# Trials\n## Trial 1\n- **Model:** `Gemini`\n- **Model Output:**\n````text\nWrong fix.\n````\n",
                profile="csat-authoring",
            )
            self.assertEqual(res["status"], "ok")
            self.assertTrue(has_real_task_content(task_dir / "TASK.md"))
            self.assertEqual(len(parse_trials_markdown(task_dir / "AI_STUDIO_TRIALS.md")), 1)
            # Protected profile files stay completely untouched
            self.assertEqual((p_dir / "GUIDELINES.md").read_text(encoding="utf-8"), "- G-0.1 Rule\n")
            self.assertEqual((p_dir / "NOMINATED_REPOS.md").read_text(encoding="utf-8"), "- https://github.com/jax-ml/jax\n")

            # Path traversal blocked
            with self.assertRaises(ValueError):
                sync_task_files(repo_root=root, task_id="../escape", task_md_content="x", profile="csat-authoring")

    def test_stop_hook_allows_toolless_baseline_probe_and_blocks_other_agents(self) -> None:
        hook = REPO_ROOT / "scripts" / "hook_stop_require_exec.py"
        with tempfile.TemporaryDirectory() as tmp:
            # zdp-baseline-probe has tools: [] and must be allowed to stop with 0 run_command calls
            probe_payload = json.dumps(
                {
                    "agentName": "zdp-baseline-probe",
                    "cwd": tmp,
                    "fullyIdle": True,
                    "terminationReason": "NO_TOOL_CALL",
                    "executionNum": 0,
                }
            )
            proc_probe = subprocess.run(
                [sys.executable, str(hook)],
                input=probe_payload,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(json.loads(proc_probe.stdout)["decision"], "stop")

            # zdp-stump-grader MUST execute at least one run_command before stopping
            grader_payload = json.dumps(
                {
                    "agentName": "zdp-stump-grader",
                    "cwd": tmp,
                    "fullyIdle": True,
                    "terminationReason": "NO_TOOL_CALL",
                    "executionNum": 0,
                }
            )
            proc_grader = subprocess.run(
                [sys.executable, str(hook)],
                input=grader_payload,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(json.loads(proc_grader.stdout)["decision"], "continue")

    def test_baseline_probe_agent_has_zero_tools_and_no_prompt_leakage(self) -> None:
        probe_md = (REPO_ROOT / ".agents" / "agents" / "zdp-baseline-probe.md").read_text(encoding="utf-8")
        self.assertIn("tools: []", probe_md)
        body = probe_md.split("---\n", 2)[2].lower()
        for leak in ("expected results", "failure note", "csat", "reviewer", "guideline"):
            self.assertNotIn(leak, body)


if __name__ == "__main__":
    unittest.main()
