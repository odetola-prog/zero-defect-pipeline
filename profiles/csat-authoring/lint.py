#!/usr/bin/env python3
"""Profile QC Linter for `csat-authoring`."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.lint_csat_prompt import run_cli

if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv, profile="csat-authoring"))
