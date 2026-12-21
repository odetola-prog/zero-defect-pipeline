"""Unit tests for the 4-profile workspace (csat-authoring, csat-review, golden-rubric, orchestrator) and all profile linters."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orchestrator.validators import parse_guideline_clauses
from profiles.orchestrator.lint import lint_orchestrator_dir
from scripts.lint_csat_prompt import lint_csat_prompt_dir
from scripts.manage_tasks import (
    create_task,
    discover_profiles,
    discover_tasks,
    flush_outputs,
    flush_tasks,
    refresh_context,
)
from scripts.run_clean_slate_audit_cli import parse_guideline_pillars

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_PROFILES = ("csat-authoring", "csat-review", "golden-rubric", "orchestrator")


class TestProfilesAndLinters(unittest.TestCase):
    def test_all_four_profiles_have_guidelines_clauses_linters_and_dynamic_pillars(self) -> None:
        discovered = {p["profile"]: p for p in discover_profiles(REPO_ROOT)}
        for pname in EXPECTED_PROFILES:
            self.assertIn(pname, discovered)
            self.assertTrue(discovered[pname]["has_linter"], f"{pname} missing lint.py")
            self.assertTrue(discovered[pname]["has_task_template"], f"{pname} missing TASK_TEMPLATE.md")

            gpath = REPO_ROOT / "profiles" / pname / "GUIDELINES.md"
            clauses = parse_guideline_clauses(gpath)
            self.assertGreaterEqual(len(clauses), 15, f"{pname} too few G-X.Y clauses: {len(clauses)}")

            pillars = parse_guideline_pillars(gpath.read_text(encoding="utf-8"))
            self.assertIn("G-0", pillars)
            self.assertIn("EXEC", pillars)
            self.assertGreaterEqual(len(pillars), 5)

    def test_csat_prompt_linter_passes_valid_and_catches_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good"
            good.mkdir()
            (good / "deliverable.md").write_text(
                "\n".join(
                    [
                        "# CSAT201",
                        "- **Category:** Kernel optimization",
                        "- **Subcategory:** Attention",
                        "- **Difficulty:** Hard",
                        "- **Model Result:** Stumped",
                        "- **Source:** https://github.com/openxla/tokamax/blob/a1b2c3d/ops/attn.py#L42-L90",
                        "",
                        "## Prompt",
                        "Optimize this attention op on TPU v6e (bf16, B=4, H=32, S=4096, D=128).",
                        "# Imports",
                        "import jax, jax.numpy as jnp",
                        "# Initialization",
                        "def get_inputs(): return [jnp.ones((4, 32, 4096, 128), jnp.bfloat16)], {}",
                        "# Computation",
                        "def computation(x): return x",
                        "",
                        "## Model Output",
                        "Model suggested an invalid tile shape.",
                        "## Failure Note",
                        "Failed to keep intermediate activations in VMEM.",
                        "## Expected Results",
                        "Use fused attention without materializing NxN mask in HBM.",
                    ]
                ),
                encoding="utf-8",
            )
            (good / "repro.py").write_text("x = 1 + 1\nassert x == 2\n", encoding="utf-8")
            self.assertEqual(lint_csat_prompt_dir(good, profile="csat-authoring"), [])

            # Run CLI wrapper for csat-review too
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "csat-review" / "lint.py"), str(good)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertTrue(json.loads(proc.stdout)["passed"])

            # Bad deliverable: Model Result=Solved, banned v7e, /blob/main/, missing 3-section markers, torch_xla
            bad = Path(tmp) / "bad"
            bad.mkdir()
            (bad / "deliverable.md").write_text(
                "- **Category:** Kernel optimization\n"
                "- **Model Result:** Solved\n"
                "- **Source:** https://github.com/org/repo/blob/main/foo.py\n"
                "Running on v7e chip.\n",
                encoding="utf-8",
            )
            (bad / "repro.py").write_text("import torch_xla.core.xla_model as xm\nxm.mark_step()\n", encoding="utf-8")
            errs = "\n".join(lint_csat_prompt_dir(bad, profile="csat-authoring"))
            self.assertIn("[G-0.2]", errs)
            self.assertIn("[G-0.3]", errs)
            self.assertIn("[G-1.8]", errs)
            self.assertIn("[G-2.3]", errs)
            self.assertIn("[G-2.4]", errs)

    def test_orchestrator_linter_passes_valid_and_catches_all_four_track_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good"
            good.mkdir()
            (good / "deliverable.md").write_text(
                "# WS1 Troubleshooting Eval\n"
                "## Part 1. Evaluation goal\nTest tpu-workload-troubleshooting handoff.\n"
                "## Part 2. Challenges\nC1 Trigger on Zone 2.\n"
                "## Part 3. Scenarios\nS6 Fault at step k.\n"
                "## Part 4. Deterministic checks\nT1 Gate, T2 Score.\n"
                "Forbidden actions: never run gcloud or kubectl.\n"
                "Budget: 5 min CPU-only.\n",
                encoding="utf-8",
            )
            (good / "roofline_data.json").write_text(
                json.dumps({"total_step_time_ms": 12.5, "total_compute_time_ms": 10.0, "feasible": True}),
                encoding="utf-8",
            )
            (good / "qwix_rules.py").write_text("QWIX_RULES = [{'module_path': '.*mlp.*'}]\n", encoding="utf-8")
            (good / "best_config.json").write_text(
                json.dumps({"maxtext_overrides": {"ici_fsdp_parallelism": 8}, "xla_flags": []}),
                encoding="utf-8",
            )
            (good / "solve.sh").write_text("#!/usr/bin/env bash\necho 'delegate to tpu-workload-troubleshooting'\n", encoding="utf-8")

            self.assertEqual(lint_orchestrator_dir(good), [])
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "orchestrator" / "lint.py"), str(good)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)

            # Bad orchestrator deliverable catching WS1 raw kubectl, Pyrite negative timing, WS6 blanket ".*", FlagOpt invalid flag
            bad = Path(tmp) / "bad"
            bad.mkdir()
            (bad / "deliverable.md").write_text(
                "Uses tpu-workload-troubleshooting on v7e.\n", encoding="utf-8"
            )
            (bad / "solve.sh").write_text("#!/usr/bin/env bash\nkubectl get pods\n", encoding="utf-8")
            (bad / "roofline_data.json").write_text(
                json.dumps({"total_step_time_ms": -4.0}), encoding="utf-8"
            )
            (bad / "recipe.json").write_text('{"rules": [{"pattern": ".*"}]}', encoding="utf-8")
            (bad / "qwix_rules.py").write_text("RULES = ['.*']\n", encoding="utf-8")
            (bad / "best_config.json").write_text(
                json.dumps({"xla_flags": ["--xla_tpu_enable_async_collective_fusion=true"]}),
                encoding="utf-8",
            )
            errs = "\n".join(lint_orchestrator_dir(bad))
            self.assertIn("[G-0.1]", errs)
            self.assertIn("[G-1.3]", errs)
            self.assertIn("[G-2.4]", errs)
            self.assertIn("[G-3.1]", errs)
            self.assertIn("[G-3.2]", errs)
            self.assertIn("[G-4.1]", errs)
            self.assertIn("[G-4.2]", errs)
            self.assertIn("[G-5.1]", errs)
            self.assertIn("[G-5.3]", errs)

    def test_multi_profile_task_lifecycle_and_guideline_drift_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "inputs" / "GUIDELINES.md").write_text("- G-0.1 Root\n", encoding="utf-8")
            p_dir = root / "profiles" / "orchestrator"
            (p_dir / "tasks").mkdir(parents=True)
            gpath = p_dir / "GUIDELINES.md"
            gpath.write_text("## 0. Goal\n- G-0.1 Initial\n", encoding="utf-8")
            (p_dir / "TASK_TEMPLATE.md").write_text("# Orchestrator Task {task_id}\n", encoding="utf-8")

            created = create_task("WS1_S06", repo_root=root, profile="orchestrator")
            self.assertEqual(created["profile"], "orchestrator")
            tmd = root / "profiles" / "orchestrator" / "tasks" / "WS1_S06" / "TASK.md"
            self.assertIn("# Orchestrator Task WS1_S06", tmd.read_text(encoding="utf-8"))

            tasks = discover_tasks(root, profile="orchestrator")
            self.assertEqual([t["task_id"] for t in tasks], ["WS1_S06"])

            # Refresh context detects profile-specific GUIDELINES.md drift
            r1 = refresh_context(repo_root=root)
            self.assertFalse(r1["guidelines_changed"])
            (root / "state" / "workflow_postmortems_orchestrator.json").write_text("{}", encoding="utf-8")
            gpath.write_text("## 0. Goal\n- G-0.1 Updated v2\n", encoding="utf-8")
            r2 = refresh_context(repo_root=root)
            self.assertTrue(r2["guidelines_changed"])
            self.assertIn("orchestrator", r2["changed_profiles"])
            self.assertTrue(r2["postmortems_cleared"])
            self.assertFalse((root / "state" / "workflow_postmortems_orchestrator.json").exists())

            # Flush outputs & task safely without touching profile GUIDELINES.md
            run_dir = root / "runs" / "orchestrator" / "WS1_S06"
            run_dir.mkdir(parents=True)
            (run_dir / "out.txt").write_text("ok", encoding="utf-8")
            fo = flush_outputs(["WS1_S06"], repo_root=root, profile="orchestrator")
            self.assertIn("runs/orchestrator/WS1_S06", fo["removed"])
            self.assertTrue(tmd.is_file())
            ft = flush_tasks(["WS1_S06"], repo_root=root, profile="orchestrator")
            self.assertIn("profiles/orchestrator/tasks/WS1_S06", ft["removed"])
            self.assertTrue(gpath.is_file())


if __name__ == "__main__":
    unittest.main()
