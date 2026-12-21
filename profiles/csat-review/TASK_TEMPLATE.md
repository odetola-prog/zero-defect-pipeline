# Task Specification — {task_id} (CSAT External Prompt Review)

## 1. Review Metadata
- **UID:** `{task_id}`
- **Review Stage:** `<Peer Review (4.1.1) | Final Lead Review (4.2.1)>`
- **External Author LDAP:** `<author-ldap>`
- **Assigned Category:** `<TPU Knowledge Q&A | Kernel optimization | GPU Kernel to PyTorch API conversion | Hardware profiling and debugging>`
- **Assigned Subcategory:** `<Official subcategory>`
- **Target Hardware:** `<TPU v6e | TPU7x (v7x)>`

## 2. External Author Submission Location
Drop the external author's full tracker row / prompt / code into `EXTERNAL_SUBMISSION/` inside this task folder (e.g., `EXTERNAL_SUBMISSION/deliverable.md` and optional `EXTERNAL_SUBMISSION/repro.py`).

## 3. Reviewer Focus Notes (Optional)
- Verify all code runs and reproduces the claimed bug/behavior from scratch.
- Verify the prompt genuinely stumps or partially stumps the baseline (`Model Result != Solved`).
- Verify exact math, physical TPU specs, pinned `#L...` source links, adaptation disclosures, and zero false positives.
- Issue one of: `UNCONDITIONAL_APPROVAL` (`Peer Approved`/`Complete`), `CONDITIONAL_APPROVAL`, `MINOR_REVISION_REQUESTED`, or `SEND_BACK_BLOCKERS` (`Changes Required`).
