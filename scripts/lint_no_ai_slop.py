#!/usr/bin/env python3
"""Deterministic Anti-AI-Slop and Clean-Prose Linter.

Checks authored prose in Markdown and plain-text deliverables while safely skipping:
- Fenced code blocks (triple/quad backticks or tildes) and inline code spans
- Markdown table rows, HTML comments, URLs, and HTML entities
- Verbatim blockquotes (`> ...`) and required 1-line `Hardware: ... | Software: ...` records
- Verbatim `## Model Output` sections (failed baseline responses that must stay unaltered)

Flags hard AI-slop violations:
- Em dashes (U+2014) and spaced en dashes (` – `)
- Semicolons (`;`) in prose sentences
- Prose arrows (`→`, `←`, `->`) and inline bullet dots (`•`, ` · `)
- Vertical bars (` | `) used as prose separators outside tables and verification records
- Stock contrast formulas ("not just X, it's Y", "isn't just X", "not only X, but also Y", "no X, no Y, just Z")
- High-signal AI-slop filler, meta-framing, and buzzword phrases
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"`+[^`]*`+")
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
VERIFICATION_RECORD_RE = re.compile(
    r"Hardware:\s*.+\|\s*Software:\s*.+\|\s*Code:\s*.+\|\s*Command:\s*.+\|\s*Date:\s*\d{4}-\d{2}-\d{2}"
)
# Sections whose body holds verbatim third-party/baseline outputs or raw JSON blobs
SKIP_SECTION_HEADINGS = frozenset(
    {
        "model output",
        "verbatim baseline model failure output",
        "observed model output",
        "grounding",
        "rubric",
    }
)

# Machine-verifiable hard AI-slop patterns
PROSE_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "EM_DASH",
        re.compile(r"\u2014"),
        "Em dash found in prose (replace with a period, comma, colon, or parentheses).",
    ),
    (
        "ASCII_EM_DASH",
        re.compile(r"(?<=[A-Za-z0-9)\"'])--(?=[A-Za-z0-9(\"'`])|\s--\s"),
        "Double-hyphen em dash ('--') found in prose (replace with a period, comma, colon, or parentheses).",
    ),
    (
        "SPACED_EN_DASH",
        re.compile(r"\s\u2013\s"),
        "Spaced en dash used as clause dash in prose (replace with a period, comma, or parentheses).",
    ),
    (
        "PROSE_SEMICOLON",
        re.compile(r";"),
        "Semicolon found in prose (split into separate sentences or use a conjunction).",
    ),
    (
        "PROSE_ARROW",
        re.compile(r"(?:\u2192|\u2190|\s->\s)"),
        "Arrow symbol found in prose (write the relationship in plain words).",
    ),
    (
        "INLINE_BULLET_DOT",
        re.compile(r"(?:\u2022|\s\u00b7\s)"),
        "Inline bullet dot found in prose (use normal punctuation or a real list).",
    ),
    (
        "PROSE_VERTICAL_BAR",
        re.compile(r"\s\|\s"),
        "Vertical bar separator found in prose (use commas or separate sentences).",
    ),
    (
        "STOCK_CONTRAST",
        re.compile(
            r"\b(?:this\s+is(?:n't|\s+not)\s+just\b|it(?:'s|\s+is)\s+not\s+just\b|"
            r"not\s+only\b.{1,80}\bbut\s+also\b|"
            r"no\s+[A-Za-z]+,\s*no\s+[A-Za-z]+,\s*just\s+[A-Za-z]+)",
            re.IGNORECASE,
        ),
        "Stock AI contrast formula found ('not just X, it's Y' / 'not only X, but also Y'). State the claim directly.",
    ),
    (
        "AI_SLOP_BUZZWORD",
        re.compile(
            r"\b(?:"
            r"delve(?:\s+into)?|"
            r"pivotal|"
            r"tapestry|"
            r"holistically|"
            r"synergistic|"
            r"transformative\s+excellence|"
            r"unlocking\s+potential|"
            r"unlock(?:s|ing)?\s+value|"
            r"profound\s+shift|"
            r"limitless\s+possibilities|"
            r"moment\s+for\s+action|"
            r"in\s+today'?s\s+fast[- ]paced|"
            r"seamless\s+user\s+experience|"
            r"vibrant\s+future|"
            r"testament\s+to|"
            r"below\s+is\s+a\s+polished|"
            r"heavy\s+lifting|"
            r"value[- ]led|"
            r"structurally\s+lower|"
            r"scalable\s+spans\s+and\s+layers|"
            r"strategic\s+value\s+drivers|"
            r"in\s+conclusion,"
            r")\b",
            re.IGNORECASE,
        ),
        "AI-slop filler, buzzword, or meta-framing phrase found. Rewrite in plain, specific language.",
    ),
]

TXT_RAW_BLOCK_BANNERS = (
    "VERIFICATION SCRIPT",
    "VERIFICATION RESULTS",
)


def _normalize_heading(line: str) -> tuple[int, str] | None:
    m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
    if not m:
        return None
    level = len(m.group(1))
    title = re.sub(r"[`*_]", "", m.group(2)).strip().lower()
    # Strip trailing parenthetical qualifiers like "(for Check 2)"
    title = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    return level, title


def _scrub_inline_exemptions(line: str) -> str:
    """Replace inline code spans, URLs, and HTML entities with neutral tokens before prose checks."""
    cleaned = INLINE_CODE_RE.sub("CODE", line)
    cleaned = URL_RE.sub("URL", cleaned)
    cleaned = HTML_ENTITY_RE.sub(" ", cleaned)
    return cleaned


def lint_prose_text(text: str, filename: str = "deliverable.md") -> list[dict[str, Any]]:
    """Scan authored prose lines for AI-slop punctuation, stock formulas, and filler."""
    findings: list[dict[str, Any]] = []
    lines = text.splitlines()
    is_plain_txt = filename.lower().endswith(".txt")

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_html_comment = False
    skip_section_level: int | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()

        # In plain-text golden_solution.txt, stop prose linting once embedded verify.py or verbatim logs begin
        if is_plain_txt and any(stripped.strip("-=# ").upper().startswith(b) for b in TXT_RAW_BLOCK_BANNERS):
            break

        # Track multi-line HTML comments
        if in_html_comment:
            if "-->" in stripped:
                in_html_comment = False
            continue
        if stripped.startswith("<!--"):
            if "-->" not in stripped:
                in_html_comment = True
            continue

        # Track fenced code blocks cleanly
        m_fence = FENCE_OPEN_RE.match(raw_line)
        if m_fence:
            tok = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and stripped == tok:
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue
        if in_fence:
            continue

        # Track verbatim sections like `## Model Output`
        hdr = _normalize_heading(stripped)
        if hdr is not None:
            level, title = hdr
            if skip_section_level is not None and level <= skip_section_level:
                skip_section_level = None
            if title in SKIP_SECTION_HEADINGS or any(
                title.startswith(s) for s in ("model output", "verbatim baseline", "observed model output")
            ):
                skip_section_level = level
                continue
        if skip_section_level is not None:
            continue

        if not stripped:
            continue

        # Skip Markdown table rows, blockquotes, and 1-line verification records
        if stripped.startswith("|") or stripped.startswith(">"):
            continue
        if VERIFICATION_RECORD_RE.search(stripped):
            continue
        # Skip pure Markdown horizontal rules and plain-text underline rules
        if re.match(r"^[-*_=]{3,}$", stripped):
            continue

        scrubbed = _scrub_inline_exemptions(raw_line)

        for rule_id, pattern, message in PROSE_RULES:
            m = pattern.search(scrubbed)
            if m:
                findings.append(
                    {
                        "file": filename,
                        "line": line_no,
                        "rule": rule_id,
                        "match": m.group(0),
                        "message": message,
                        "excerpt": stripped[:140],
                    }
                )

    return findings


def lint_path_for_ai_slop(target: Path) -> list[str]:
    """Lint a single file or directory of deliverables and return formatted error strings."""
    if not target.exists():
        return [f"[NO-SLOP] Target path does not exist: {target}"]

    if target.is_file():
        files = [target]
        base = target.parent
    else:
        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in (".md", ".txt")
        )
        base = target

    errors: list[str] = []
    for fpath in files:
        rel = str(fpath.relative_to(base))
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for item in lint_prose_text(text, filename=rel):
            errors.append(
                f"[NO-SLOP:{item['rule']}] {item['file']}:L{item['line']} {item['message']} "
                f"(excerpt: {item['excerpt']!r})"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check Markdown and text deliverables for em dashes, prose semicolons, arrows, and AI slop."
    )
    parser.add_argument("targets", nargs="+", help="One or more files or directories to lint.")
    args = parser.parse_args(argv)

    resolved_targets = [Path(t).resolve() for t in args.targets]
    errors: list[str] = []
    for target in resolved_targets:
        errors.extend(lint_path_for_ai_slop(target))

    report: dict[str, Any] = {
        "target": str(resolved_targets[0]),
        "targets": [str(t) for t in resolved_targets],
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
