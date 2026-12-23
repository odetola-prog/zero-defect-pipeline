# Task Specification: Pre-CSAT068_Train2 (CSAT External Prompt Review)

## 1. Review Metadata
- **UID:** `Pre-CSAT068_Train2`
- **Review Stage:** `Peer Review (4.1.1)`
- **External Author LDAP:** `igebru`
- **Assigned Category:** `Hardware profiling and debugging`
- **Assigned Subcategory:** `Compilation cache and runtime failures`
- **Difficulty:** `Hard`
- **Has Code:** `Yes`
- **Claimed Model Result:** `Stumped`
- **Target Hardware:** `TPU v6e (v6e-16, 4 hosts)`
- **Source (URL / repo path):** `https://github.com/jax-ml/jax/issues/35925`
- **AI Studio Link:** `https://aistudio.google.com/app/prompts?state=%7B%22ids%22:%5B%221wogd14YVfx1domw6UNdAvOKAaOBhKqiS%22%5D,%22action%22:%22open%22,%22userId%22:%22108584834306259962778%22,%22resourceKeys%22:%7B%221wogd14YVfx1domw6UNdAvOKAaOBhKqiS%22:%220-AknxERtBcrGpidga1Qfhrw%22%7D%7D&usp=sharing`

## 2. External Author Submission Location
The external author's verbatim tracker row and standalone script are staged read-only inside `EXTERNAL_SUBMISSION/`:
- `EXTERNAL_SUBMISSION/deliverable.md`: Complete verbatim tracker submission from `igebru` (Prompt, Failure Note, Model Output, Expected Results, Source, AI Studio Link, and metadata).
- `EXTERNAL_SUBMISSION/repro.py`: Verbatim standalone Python snippet extracted from the Prompt for syntax, AST, and execution verification.

## 3. Reviewer Focus Notes
- Never modify `EXTERNAL_SUBMISSION/` (`G-0.1`).
- Run `python3 profiles/csat-review/lint.py profiles/csat-review/tasks/Pre-CSAT068_Train2/EXTERNAL_SUBMISSION` and independently verify `EXTERNAL_SUBMISSION/repro.py` via `run_command` (`G-2.1`).
- Verify `Model Result` (`Stumped`), `Failure Note`, `Expected Results`, `Source`, and `Prompt` against `profiles/csat-review/GUIDELINES.md` (`G-0.1` to `G-4.4`). Do NOT flag AI slop or em dashes in the external author's submission as defects (keep only our own review packet free of AI slop per `.agents/rules/no-ai-slop.md`).
- Inspect upstream source `https://github.com/jax-ml/jax/issues/35925` (if reachable) and check whether `Prompt`, `Expected Results`, `Failure Note`, and `Model Output` accurately match the real TPU v6e Splash Attention bug, multi-host vs. single-host mechanics, and whether the baseline model was truly stumped (`G-2.3`, `G-2.5`, `G-2.6`).
- Issue one of: `UNCONDITIONAL_APPROVAL` (`Peer Approved` / `Complete`), `CONDITIONAL_APPROVAL`, `MINOR_REVISION_REQUESTED`, or `SEND_BACK_BLOCKERS` (`Changes Required`).
