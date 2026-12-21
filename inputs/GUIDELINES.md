# Canonical Engineering Guidelines (Smoke-Test Specification)

Every deliverable must satisfy all numbered clauses below with zero exceptions.

## 1. Self-Containment & Packaging
- **G-1.1:** The deliverable must include `deliverable.md`, `semver_tool.py`, and `test_semver.py` inside `deliverable/`.
- **G-1.2:** `semver_tool.py` and `test_semver.py` must use ONLY the Python 3.10+ standard library (zero third-party imports or undeclared dependencies).
- **G-1.3:** `deliverable.md` must document exact, runnable commands and verbatim expected output matching actual execution.

## 2. SemVer 2.0.0 Parsing & Precedence Rules
- **G-2.1:** Parse valid SemVer 2.0.0 strings `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` and reject malformed inputs (empty strings, leading zeros on numeric core identifiers like `01.0.0`, missing patch like `1.2`, leading `v` prefix like `v1.0.0`, trailing hyphen like `1.0.0-`) by raising `ValueError`.
- **G-2.2:** Compare `MAJOR`, `MINOR`, then `PATCH` numerically as integers.
- **G-2.3:** A normal release version has strictly higher precedence than a pre-release version with the same core tuple (e.g., `1.0.0-alpha < 1.0.0`).
- **G-2.4:** Pre-release dot-separated identifiers must be compared left-to-right as follows:
  - Identifiers consisting only of ASCII digits MUST be compared numerically (`1.0.0-alpha.2 < 1.0.0-alpha.10`).
  - Numeric identifiers ALWAYS have lower precedence than non-numeric identifiers (`1.0.0-1 < 1.0.0-alpha`).
  - Identifiers with letters or hyphens are compared lexically in ASCII sort order.
  - A larger set of pre-release fields has higher precedence if all preceding identifiers are equal (`1.0.0-alpha < 1.0.0-alpha.1`).
- **G-2.5:** Build metadata (`+...`) MUST be ignored when determining version precedence (`1.2.3+build.1 == 1.2.3+build.99`).

## 3. CLI Interface & Exit Codes
- **G-3.1:** Running `python3 semver_tool.py <left> <right>` on valid versions must print valid JSON to stdout containing keys `left`, `right`, `comparison` (`-1`, `0`, or `1`), and `relation` (`"<"`, `"=="`, or `">"`) and exit with code `0`.
- **G-3.2:** Invalid inputs passed to the CLI must print a JSON object with an `"error"` key to stderr and exit with code `2`.

## 4. Testing & Verification
- **G-4.1:** `test_semver.py` must run cleanly via `python3 -m unittest` with exit code `0` and cover core precedence, pre-release precedence (including numeric vs alphanumeric), build metadata, and invalid inputs.
- **G-4.2:** All executions must be deterministic across repeated runs and produce zero warnings or uncaught tracebacks.

## 5. Quality Invariants
- **G-5.1:** Zero fabricated claims or mismatched code-vs-prose outputs.
- **G-5.2:** All outputs must remain self-contained and reproducible from a clean environment.
