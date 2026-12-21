#!/usr/bin/env python3
"""Exports Pydantic handoff contracts to JSON Schema files for CLI `--json-schema`."""

from __future__ import annotations

import json
from pathlib import Path

from schemas.contracts import (
    ArbiterRuling,
    AuthorSubmission,
    CleanRoomAuditVerdict,
    OrchestratorLedger,
    OutputPackageReport,
    ReviewerVerdict,
)

SCHEMAS = {
    "author_submission.schema.json": AuthorSubmission,
    "reviewer_verdict.schema.json": ReviewerVerdict,
    "litmus_verdict.schema.json": CleanRoomAuditVerdict,
    "arbiter_ruling.schema.json": ArbiterRuling,
    "output_package.schema.json": OutputPackageReport,
    "orchestrator_ledger.schema.json": OrchestratorLedger,
}


def export_all(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, model in SCHEMAS.items():
        schema = model.model_json_schema()
        target = output_dir / filename
        target.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        written.append(target)
    return written


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "generated"
    paths = export_all(out_dir)
    for path in paths:
        print(f"Exported {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
