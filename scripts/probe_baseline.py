#!/usr/bin/env python3
"""Multi-trial baseline probe, AI Studio trials parser, nominated-repo parser, and safe task sync.

Pure Python stdlib helper supporting `Run 0` (`workflows/csat_scout_workflow.py`):
- Parses 1..10 user-pasted AI Studio trials from `AI_STUDIO_TRIALS.md` (handles nested code fences cleanly)
- Writes structured trial logs back to `AI_STUDIO_TRIALS.md` with safe outer fences
- Merges user inline nominated repos + `profiles/csat-authoring/NOMINATED_REPOS.md` (custom first, catalog second)
- Optionally runs 1..10 stateless zero-tool/zero-grounding Gemini REST API probes (`GEMINI_API_KEY`)
- Safely syncs ONLY `TASK.md` and/or `AI_STUDIO_TRIALS.md` inside `profiles/<profile>/tasks/<TASK_ID>/`
  while strictly protecting `GUIDELINES.md`, `lint.py`, `NOMINATED_REPOS.md`, and `TASK_TEMPLATE.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.manage_tasks import SAFE_ID_RE, create_task, strip_html_comments

ALLOWED_TASK_SYNC_FILES = frozenset({"TASK.md", "AI_STUDIO_TRIALS.md"})
TRIAL_HEADER_RE = re.compile(r"^##\s+Trial\s+(\d+)\b.*$", re.IGNORECASE)
FENCE_LINE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
META_FIELD_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(Model|AI\s+Studio\s+Link|Source|Verdict)(?:\s*:\s*\*\*|\*\*\s*:|\s*:)\s*(.*)$",
    re.IGNORECASE,
)
OUTPUT_MARKER_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?Model\s+Output(?:\s*:\s*\*\*|\*\*\s*:|\s*:)\s*(.*)$",
    re.IGNORECASE,
)
GITHUB_SHORTHAND_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/(?:issues|pull|blob|tree)/[^\s]+)?$")
PLACEHOLDER_TOKENS = (
    "<Paste the repo code excerpt",
    "<Paste model output here",
    "<Paste the exact plain-text engineer prompt",
    "<https://github.com/...>",
)


def _validate_id(value: str, label: str = "identifier") -> str:
    if not SAFE_ID_RE.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}. Use letters, digits, '.', '_', or '-' only (max 64 chars)."
        )
    return value


def _fence_for(text: str, lang: str = "text") -> tuple[str, str]:
    """Return an opening and closing backtick fence strictly longer than any backtick run in text."""
    longest = 0
    for match in re.finditer(r"`+", text or ""):
        longest = max(longest, len(match.group(0)))
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}", ticks


def _clean_inline_value(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val.startswith("`") and val.endswith("`"):
        val = val[1:-1].strip()
    if val in ("<URL>", "<none>", "N/A", "n/a", "-"):
        return ""
    return val


def _unwrap_outer_fence(raw_block: str) -> str:
    """Strip one outer markdown fence if the entire block is wrapped in one (preserving inner fences)."""
    lines = raw_block.strip().splitlines()
    if len(lines) < 2:
        return raw_block.strip()
    m_open = FENCE_LINE_RE.match(lines[0].strip())
    if not m_open:
        return raw_block.strip()
    fence_char = m_open.group(1)[0]
    fence_len = len(m_open.group(1))
    last = lines[-1].strip()
    if len(last) >= fence_len and set(last) == {fence_char}:
        return "\n".join(lines[1:-1]).strip()
    return raw_block.strip()


def _is_meaningful_output(text: str) -> bool:
    stripped = strip_html_comments(text or "").strip()
    if not stripped:
        return False
    for tok in PLACEHOLDER_TOKENS:
        if tok in stripped and len(stripped) < 220:
            return False
    return True


def parse_trials_markdown(trials_path: Path) -> list[dict[str, Any]]:
    """Parse all non-empty `## Trial <N>` entries from `AI_STUDIO_TRIALS.md`.

    Handles nested triple-backtick code blocks inside pasted AI Studio responses safely by
    splitting on top-level `## Trial <N>` section headers and unwrapping only the outer fence.
    """
    if not trials_path.is_file():
        return []

    raw_text = trials_path.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()

    sections: list[tuple[int, list[str]]] = []
    cur_num: int | None = None
    cur_lines: list[str] = []

    for line in lines:
        m_hdr = TRIAL_HEADER_RE.match(line.strip())
        if m_hdr:
            if cur_num is not None:
                sections.append((cur_num, cur_lines))
            cur_num = int(m_hdr.group(1))
            cur_lines = []
        elif cur_num is not None:
            cur_lines.append(line)

    if cur_num is not None:
        sections.append((cur_num, cur_lines))

    parsed: list[dict[str, Any]] = []
    for trial_num, sec_lines in sections:
        model = ""
        ai_studio_link = ""
        source = ""
        verdict = ""
        output_lines: list[str] = []
        in_output = False

        for ln in sec_lines:
            if not in_output:
                m_out = OUTPUT_MARKER_RE.match(ln)
                if m_out:
                    in_output = True
                    trailing = m_out.group(1).strip()
                    if trailing:
                        output_lines.append(trailing)
                    continue
                m_meta = META_FIELD_RE.match(ln)
                if m_meta:
                    key = re.sub(r"\s+", " ", m_meta.group(1).strip().lower())
                    val = _clean_inline_value(m_meta.group(2))
                    if key == "model":
                        model = val
                    elif key == "ai studio link":
                        ai_studio_link = val
                    elif key == "source":
                        source = val
                    elif key == "verdict":
                        verdict = val
            else:
                output_lines.append(ln)

        raw_output = "\n".join(output_lines).strip()
        unwrapped = _unwrap_outer_fence(raw_output)
        if not _is_meaningful_output(unwrapped):
            continue

        resolved_source = source or ("ai_studio_manual" if ai_studio_link else "manual_pasted")
        entry: dict[str, Any] = {
            "trial_num": trial_num,
            "model": model or "unspecified",
            "ai_studio_link": ai_studio_link,
            "source": resolved_source,
            "model_output": unwrapped,
        }
        if verdict:
            entry["verdict"] = verdict
        parsed.append(entry)

    parsed.sort(key=lambda item: item["trial_num"])
    return parsed


def format_trials_markdown(
    task_id: str,
    trials: list[dict[str, Any]],
    prompt_version: int = 1,
) -> str:
    """Render trials cleanly into `AI_STUDIO_TRIALS.md` using collision-free outer fences."""
    lines = [
        f"# AI Studio Multi-Trial Stumping Log — {task_id}",
        "",
        f"- **Prompt Version:** `v{prompt_version}`",
        f"- **Recorded Trials:** `{len(trials)}`",
        "",
        "Paste **2 to 10 fresh AI Studio runs** of the same prompt below (fresh session, tools OFF, grounding OFF),",
        "or let `Run 0` (`auto_probe=true`) populate automated baseline probes automatically.",
        "",
    ]

    if not trials:
        lines.extend(
            [
                "## Trial 1",
                "- **Model:** `Gemini 3.7 Flash`",
                "- **AI Studio Link:** ``",
                "- **Model Output:**",
                "````text",
                "<!-- Paste Trial 1 verbatim Model Output here -->",
                "````",
                "",
                "## Trial 2",
                "- **Model:** `Gemini 3.7 Flash`",
                "- **AI Studio Link:** ``",
                "- **Model Output:**",
                "````text",
                "<!-- Paste Trial 2 verbatim Model Output here (add ## Trial 3 .. ## Trial 10 as needed) -->",
                "````",
                "",
            ]
        )
        return "\n".join(lines)

    for idx, tr in enumerate(trials, start=1):
        t_num = int(tr.get("trial_num", idx))
        model = str(tr.get("model", "unspecified") or "unspecified")
        link = str(tr.get("ai_studio_link", "") or "")
        source = str(tr.get("source", "automated_probe") or "automated_probe")
        verdict = str(tr.get("verdict", "") or "")
        output = str(tr.get("model_output", "") or "").strip()
        open_f, close_f = _fence_for(output, lang="text")

        lines.append(f"## Trial {t_num}")
        lines.append(f"- **Model:** `{model}`")
        lines.append(f"- **Source:** `{source}`")
        lines.append(f"- **AI Studio Link:** `{link}`")
        if verdict:
            lines.append(f"- **Verdict:** `{verdict}`")
        lines.append("- **Model Output:**")
        lines.append(open_f)
        lines.append(output)
        lines.append(close_f)
        lines.append("")

    return "\n".join(lines)


def _normalize_repo_entry(raw_entry: str) -> tuple[str, str]:
    """Split a bullet/inline item into (normalized_target_url_or_ref, notes)."""
    text = raw_entry.strip().lstrip("-*").strip()
    if not text:
        return "", ""

    notes = ""
    # Extract markdown link [label](url) if present
    m_md = re.search(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", text)
    if m_md:
        target = m_md.group(2).strip()
        rest = (text[: m_md.start()] + text[m_md.end() :]).strip(" -–—:;()")
        return target, rest

    # Extract URL anywhere in line
    m_url = re.search(r"https?://[^\s`)\]>]+", text)
    if m_url:
        target = m_url.group(0).rstrip(".,;:")
        rest = (text[: m_url.start()] + text[m_url.end() :]).strip(" `")
        rest = rest.strip("()")
        return target, rest

    # Handle bare `owner/repo` or `owner/repo (focus: ...)`
    parts = text.split(None, 1)
    head = parts[0].strip("`").rstrip(",;:")
    tail = parts[1].strip(" ()") if len(parts) > 1 else ""
    if GITHUB_SHORTHAND_RE.match(head):
        return f"https://github.com/{head}", tail
    return head, tail


def parse_nominated_repos(
    nominated_md_path: Path | None = None,
    inline_repos: str = "",
) -> list[dict[str, str]]:
    """Merge inline nominated repos + NOMINATED_REPOS.md, deduplicated in priority order.

    Priority order:
      1. Inline `repos="..."` targets passed to `Run 0` (`origin="inline"`)
      2. Custom targets under `## Custom Nominated Targets` in `NOMINATED_REPOS.md` (`origin="custom_nominated"`)
      3. Priority catalog targets under `## Priority Nominated Repos` (`origin="priority_catalog"`)
    """
    inline_items: list[dict[str, str]] = []
    if inline_repos and inline_repos.strip():
        for chunk in re.split(r"[,;\n]+", inline_repos):
            target, notes = _normalize_repo_entry(chunk)
            if target:
                inline_items.append({"target": target, "notes": notes, "origin": "inline"})

    custom_items: list[dict[str, str]] = []
    catalog_items: list[dict[str, str]] = []

    if nominated_md_path and nominated_md_path.is_file():
        raw = strip_html_comments(nominated_md_path.read_text(encoding="utf-8", errors="replace"))
        section = "catalog"
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                lower = stripped.lower()
                if "custom" in lower:
                    section = "custom"
                elif "priority" in lower or "catalog" in lower:
                    section = "catalog"
                continue
            if not re.match(r"^[-*]\s+", stripped):
                continue
            target, notes = _normalize_repo_entry(stripped)
            if not target:
                continue
            bucket = custom_items if section == "custom" else catalog_items
            origin = "custom_nominated" if section == "custom" else "priority_catalog"
            bucket.append({"target": target, "notes": notes, "origin": origin})

    merged: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in [*inline_items, *custom_items, *catalog_items]:
        key = item["target"].rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def run_gemini_api_probes(
    prompt: str,
    runs: int = 3,
    model: str = "gemini-2.5-flash",
    api_key: str = "",
    temperature: float = 0.7,
    timeout: int = 120,
) -> list[dict[str, Any]]:
    """Run 1..10 stateless zero-tool, zero-grounding Gemini REST API calls.

    Uses the `x-goog-api-key` header (never embeds the key in URLs or logs).
    """
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Either set GEMINI_API_KEY for probe_mode='gemini_api', "
            "or use the default probe_mode='antigravity' (no API key required)."
        )

    safe_runs = max(1, min(10, int(runs)))
    clean_model = model.removeprefix("models/").strip() or "gemini-2.5-flash"
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"

    payload_bytes = json.dumps(
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
    ).encode("utf-8")

    results: list[dict[str, Any]] = []
    for trial_num in range(1, safe_runs + 1):
        req = urllib.request.Request(
            endpoint,
            data=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": resolved_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            candidates = body.get("candidates") or []
            parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
            text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
            results.append(
                {
                    "trial_num": trial_num,
                    "model": clean_model,
                    "source": "gemini_api_stateless",
                    "ai_studio_link": "",
                    "model_output": text.strip(),
                    "error": "",
                }
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            results.append(
                {
                    "trial_num": trial_num,
                    "model": clean_model,
                    "source": "gemini_api_stateless",
                    "ai_studio_link": "",
                    "model_output": "",
                    "error": f"HTTP {exc.code}: {err_body}",
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "trial_num": trial_num,
                    "model": clean_model,
                    "source": "gemini_api_stateless",
                    "ai_studio_link": "",
                    "model_output": "",
                    "error": str(exc),
                }
            )
    return results


def has_real_task_content(task_md_path: Path) -> bool:
    """Return True if TASK.md has non-placeholder prompt/source content already authored."""
    if not task_md_path.is_file():
        return False
    raw = strip_html_comments(task_md_path.read_text(encoding="utf-8", errors="replace"))
    if not raw.strip():
        return False
    # Check if still unmodified template placeholders
    placeholder_hits = sum(1 for tok in PLACEHOLDER_TOKENS if tok in raw)
    if placeholder_hits >= 2:
        return False
    if "<Paste the repo code excerpt" in raw or "<Exact official subcategory" in raw:
        return False
    return True


def sync_task_files(
    repo_root: Path,
    task_id: str,
    task_md_content: str | None = None,
    trials_md_content: str | None = None,
    profile: str = "csat-authoring",
) -> dict[str, Any]:
    """Safely create/update ONLY `TASK.md` and/or `AI_STUDIO_TRIALS.md` inside a profile task folder.

    Strictly refuses to modify `GUIDELINES.md`, `lint.py`, `NOMINATED_REPOS.md`, or any path outside
    `profiles/<profile>/tasks/<task_id>/`.
    """
    _validate_id(profile, label="profile")
    _validate_id(task_id, label="task_id")

    root_resolved = repo_root.resolve()
    task_dir = (root_resolved / "profiles" / profile / "tasks" / task_id).resolve()
    expected_parent = (root_resolved / "profiles" / profile / "tasks").resolve()
    if task_dir.parent != expected_parent:
        raise ValueError(f"Path traversal blocked for task_id={task_id!r}")

    if not task_dir.exists():
        create_task(task_id=task_id, repo_root=root_resolved, overwrite=False, profile=profile)

    written: dict[str, str] = {}
    updates: list[tuple[str, str | None]] = [
        ("TASK.md", task_md_content),
        ("AI_STUDIO_TRIALS.md", trials_md_content),
    ]
    for filename, content in updates:
        if content is None:
            continue
        if filename not in ALLOWED_TASK_SYNC_FILES:
            raise ValueError(f"Refusing to write non-allowlisted file: {filename}")
        dest = (task_dir / filename).resolve()
        if dest.parent != task_dir:
            raise ValueError(f"Refusing to write outside task directory: {dest}")
        dest.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        written[str(dest.relative_to(root_resolved))] = digest

    return {
        "status": "ok",
        "profile": profile,
        "task_id": task_id,
        "written": written,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CSAT Run 0 helper: trials parser, nominated repos, API probes, safe task sync.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pt = sub.add_parser("parse-trials", help="Parse non-empty trials from AI_STUDIO_TRIALS.md")
    p_pt.add_argument("path", help="Path to AI_STUDIO_TRIALS.md")
    p_pt.add_argument("--out", default="", help="Optional JSON output path")

    p_wt = sub.add_parser("write-trials", help="Render trials JSON to AI_STUDIO_TRIALS.md")
    p_wt.add_argument("--trials-file", required=True, help="Output markdown path")
    p_wt.add_argument("--task-id", required=True)
    p_wt.add_argument("--input-json", required=True, help="JSON file containing list of trial dicts")
    p_wt.add_argument("--prompt-version", type=int, default=1)

    p_nr = sub.add_parser("nominated-repos", help="Merge inline repos + NOMINATED_REPOS.md")
    p_nr.add_argument("--file", default="profiles/csat-authoring/NOMINATED_REPOS.md")
    p_nr.add_argument("--inline", default="")
    p_nr.add_argument("--out", default="", help="Optional JSON output path")

    p_ap = sub.add_parser("api-probe", help="Run stateless zero-tool Gemini API probes (uses GEMINI_API_KEY)")
    p_ap.add_argument("--prompt-file", required=True)
    p_ap.add_argument("--runs", type=int, default=3)
    p_ap.add_argument("--model", default="gemini-2.5-flash")
    p_ap.add_argument("--temperature", type=float, default=0.7)
    p_ap.add_argument("--out", default="", help="Optional JSON output path")

    p_st = sub.add_parser("sync-task", help="Safely sync TASK.md and/or AI_STUDIO_TRIALS.md into profile task dir")
    p_st.add_argument("--task-id", required=True)
    p_st.add_argument("--profile", default="csat-authoring")
    p_st.add_argument("--task-file", default="")
    p_st.add_argument("--trials-file", default="")
    p_st.add_argument("--repo-root", default=str(REPO_ROOT))

    p_ck = sub.add_parser("check-task-ready", help="Check whether TASK.md already contains real non-placeholder content")
    p_ck.add_argument("path", help="Path to TASK.md")
    p_ck.add_argument("--out", default="", help="Optional JSON output path")

    return p


def _write_optional_out(out_str: str, payload: dict[str, Any]) -> None:
    if out_str:
        out_p = Path(out_str)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "parse-trials":
        trials = parse_trials_markdown(Path(args.path))
        payload = {"trials_count": len(trials), "trials": trials}
        _write_optional_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "write-trials":
        raw = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        trials = raw["trials"] if isinstance(raw, dict) and "trials" in raw else raw
        md = format_trials_markdown(args.task_id, trials, prompt_version=args.prompt_version)
        out_path = Path(args.trials_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(json.dumps({"status": "ok", "path": str(out_path), "trials_count": len(trials)}, indent=2))
        return 0

    if args.cmd == "nominated-repos":
        targets = parse_nominated_repos(Path(args.file), inline_repos=args.inline)
        payload = {"count": len(targets), "targets": targets}
        _write_optional_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "api-probe":
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
        trials = run_gemini_api_probes(
            prompt=prompt_text,
            runs=args.runs,
            model=args.model,
            temperature=args.temperature,
        )
        payload = {"trials_count": len(trials), "trials": trials}
        _write_optional_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "sync-task":
        task_content = Path(args.task_file).read_text(encoding="utf-8") if args.task_file else None
        trials_content = Path(args.trials_file).read_text(encoding="utf-8") if args.trials_file else None
        res = sync_task_files(
            repo_root=Path(args.repo_root),
            task_id=args.task_id,
            task_md_content=task_content,
            trials_md_content=trials_content,
            profile=args.profile,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "check-task-ready":
        p = Path(args.path)
        payload = {"exists": p.is_file(), "has_real_content": has_real_task_content(p)}
        _write_optional_out(args.out, payload)
        print(json.dumps(payload, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
