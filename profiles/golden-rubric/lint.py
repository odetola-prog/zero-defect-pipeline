#!/usr/bin/env python3
"""Profile QC Linter for `golden-rubric` (Version 2.0 Golden Solutions, Grounding & Rubrics)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.lint_csat_deliverable import lint_deliverable_dir


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python3 profiles/golden-rubric/lint.py <deliverable_dir>", file=sys.stderr)
        return 2
    target = Path(argv[1]).resolve()
    errors = lint_deliverable_dir(target)
    report = {
        "target_dir": str(target),
        "profile": "golden-rubric",
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
