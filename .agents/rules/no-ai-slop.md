---
trigger: always_on
description: "Bans AI slop, em dashes, prose semicolons, arrows, stock contrast formulas, passive voice, and buzzword filler across all responses, deliverables, prompts, rubrics, and summaries."
---
# Writing Quality and Anti-AI-Slop Standard

Every response, deliverable, golden solution, rubric criterion, CSAT prompt, failure note, expected results block, review packet, feedback reply, and audit summary in this repository must use clear, direct, natural prose with zero AI slop.

## 1. Mandatory Bans in Authored Prose

Apply these hard rules to all authored prose outside fenced code blocks, inline code spans, Markdown tables, verbatim source quotes, and required 1-line `Hardware: ... | Software: ...` verification records:

1. **Banned Punctuation:** Never use em dashes (`—`), spaced en dashes (` – `), semicolons (`;`), prose arrows (`→`, `←`, `->`), inline bullet dots (`•`, `·`), or vertical bars (` | `) as prose separators. Use periods, commas, parentheses, or colons where needed.
2. **Banned Stock Contrast Formulas:** Never use manufactured contrast templates such as `` `It's not X, it's Y` ``, `` `This isn't just X, it's Y` ``, `` `Not only X, but also Y` ``, `` `Do Y, not X` ``, or `` `No X, no Y, just Z` ``. Concrete factual distinctions grounded in evidence (such as "The bug is in the parser, not the tokenizer") remain acceptable when stating a real technical difference plainly.
3. **Active Voice:** Name the actor performing the action ("The compiler rejects the slice" instead of "The slice was rejected").
4. **Descriptive Headings:** Write clear, neutral titles and section headings that describe the content ("Root Cause of the Layout Mismatch") rather than command-style slogans ("Fix the Layout Before Shipping").
5. **No Slogans, Meta-Framing, or AI Buzzwords:** Ban promotional filler, stock triads (`faster, smarter, more intuitive`), generic openings (`In today's fast-paced digital landscape`, `Before getting started`, `Below is a polished rewrite`), redundant endings (`In conclusion,`), canned empathy, and AI vocabulary clusters (`delve`, `pivotal`, `robust`, `tapestry`, `underscore`, `showcase`, `foster`, `intricate`, `landscape`, `testament`, `vibrant`, `seamless`, `holistically`, `synergistic`, `transformative`, `unlocking potential`, `profound shift`, `limitless possibilities`, `moment for action`, `heavy lifting`).

## 2. Five Prose Quality Checks

Read every drafted paragraph and short label aloud and fix all five failure modes:

1. **Natural Wording:** Ask "Would a person naturally say this out loud?" Replace awkward phrasing (`moved higher`, `moved lower`, `lift the cost base`, `structurally lower`, `post-COVID consumer`, `five-question pulse`, `verbatim follow-up`) with plain speech ("increased", "decreased", "raise costs", "permanent drop", "consumers after COVID-19", "five-question survey", "open-ended question").
2. **No Flowery Inflation:** Strip decoration that repeats nearby meaning or disguises simple ideas with consultant jargon ("flagship smartphones" instead of `next-generation flagship smartphones`, "streamlined management structures" instead of `scalable spans and layers`, "performance improvement" instead of `catalyzing transformative excellence`).
3. **Specific, Observable Substance:** Name the exact system, metric, error, file, or decision instead of empty abstractions (`broad-based`, `more consistent`, `stronger transparency`, `strategic value drivers`, `low-value steps`).
4. **Zero Unnecessary Words:** Delete modifiers and labels whose removal leaves the meaning unchanged ("consumer needs" instead of `practical consumer needs`).
5. **Logical Precision:** Ensure every verb fits its object and every comparison states both sides clearly ("develop, test, and scale" instead of `test, learn, and scale ideas`, "revenue decline" instead of `revenue growth decline expansion`).

## 3. Verbatim Preservation Boundary

Do not rewrite verbatim external artifacts when enforcing this rule:
- Preserve `## Model Output` verbatim (failed baseline AI responses often contain AI slop and must remain unmodified for accurate grading).
- Preserve direct upstream quotes inside `grounding.json`, blockquotes, and runnable code inside fenced code blocks.

## 4. Automated Verification Gate

Run `python3 scripts/lint_no_ai_slop.py <deliverable_dir_or_file>` (also invoked automatically by all four profile linters) and confirm exit code `0` (`"passed": true`) before submitting or approving any deliverable.
