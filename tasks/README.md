# Multi-Task Workspace (`tasks/`)

Put **one folder per task** here so you can author, review, audit, triage feedback, or flush tasks individually or in batches:

```text
tasks/
  CSAT051/
    TASK.md                  # Required: prompt, metadata, baseline failure output
    EXTRA_INSTRUCTIONS.md    # Optional: extra notes or revision requests for THIS task
    EXTERNAL_SUBMISSION/     # Optional: drop an external author's files here when YOU are the reviewer
    HUMAN_FEEDBACK.md        # Optional: paste a human reviewer's comments here to triage (agree/disagree)
  CSAT052/
    TASK.md
    ...
```

> **Quick Tip:** Never put temporary task changes inside `inputs/GUIDELINES.md`. Put cross-task notes in `inputs/EXTRA_INSTRUCTIONS.md` and task-specific notes in `tasks/<TASK_ID>/EXTRA_INSTRUCTIONS.md`.
