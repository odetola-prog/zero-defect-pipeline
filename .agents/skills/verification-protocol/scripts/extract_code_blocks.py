#!/usr/bin/env python3
"""Deterministically inventories runnable source files and fenced code blocks."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

FENCE_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)\n(.*?)```",
    re.DOTALL,
)
RUNNABLE_EXTENSIONS = {".py", ".sh", ".bash", ".js", ".mjs", ".ts"}
RUNNABLE_FENCE_LANGS = {"python", "py", "python3", "bash", "sh", "shell", "javascript", "js"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inventory_target(target_dir: Path) -> list[dict]:
    items: list[dict] = []
    if not target_dir.exists():
        return items

    for path in sorted(target_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(target_dir))
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(target_dir).parts):
            continue

        suffix = path.suffix.lower()
        if suffix in RUNNABLE_EXTENSIONS:
            content = path.read_text(encoding="utf-8", errors="replace")
            items.append(
                {
                    "artifact_path": rel,
                    "block_id": f"file:{rel}",
                    "kind": "source_file",
                    "language": suffix.lstrip("."),
                    "content_sha256": sha256_text(content),
                    "line_count": len(content.splitlines()),
                }
            )
        elif suffix == ".md":
            content = path.read_text(encoding="utf-8", errors="replace")
            for idx, match in enumerate(FENCE_RE.finditer(content), start=1):
                lang = match.group(1).strip().lower()
                body = match.group(2)
                if lang in RUNNABLE_FENCE_LANGS and body.strip():
                    items.append(
                        {
                            "artifact_path": rel,
                            "block_id": f"{rel}#block-{idx}",
                            "kind": "markdown_fence",
                            "language": lang,
                            "content_sha256": sha256_text(body),
                            "line_count": len(body.splitlines()),
                        }
                    )
    return items


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: extract_code_blocks.py <target_dir>", file=sys.stderr)
        return 2
    target = Path(argv[1]).resolve()
    inventory = inventory_target(target)
    print(json.dumps({"target_dir": str(target), "count": len(inventory), "blocks": inventory}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
