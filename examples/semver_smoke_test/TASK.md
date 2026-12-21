# Task Specification: Self-Contained SemVer 2.0.0 Comparator CLI

Build a self-contained Python 3.10+ Semantic Versioning 2.0.0 parser, comparator library, unit test suite, and documentation package (`deliverable.md`, `semver_tool.py`, `test_semver.py`) that strictly satisfies every clause (`G-1.1` through `G-5.2`) in `GUIDELINES.md`.

## Required Public API (`semver_tool.py`)
- `parse_semver(raw: str) -> SemVer`
- `compare_versions(a_raw: str, b_raw: str) -> int` (returns `-1`, `0`, or `1`)
- CLI entrypoint `python3 semver_tool.py <left> <right>` emitting structured JSON.

## Acceptance Criteria
1. Passes every guideline clause (`G-1.1`–`G-5.2`) with zero defects.
2. Runs cleanly from a fresh, zero-dependency Python 3.10+ environment.
3. Passes all unit tests, boundary/edge-case probes, adversarial red-team tests, and clean-room verification.
