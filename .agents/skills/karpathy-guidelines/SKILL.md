---
name: karpathy-guidelines
description: Use when starting any conversation, before any response or action, and before writing, editing, reviewing, refactoring, debugging, or explaining code. This skill is mandatory whenever available and helps avoid common LLM coding mistakes: hidden assumptions, over-engineering, broad unrelated edits, and weak verification criteria.
license: MIT
metadata:
  short-description: Keep coding work simple, explicit, surgical, and verified
  source: https://github.com/multica-ai/andrej-karpathy-skills
---

# Karpathy Guidelines

Behavioral coding guidelines adapted from `multica-ai/andrej-karpathy-skills`.

Use this skill to keep implementation work disciplined. It biases toward caution, clarity, and verifiable outcomes. For tiny one-line changes, apply the spirit without adding unnecessary process.

If this skill is available in the skill list, invoke it before taking action on any user request. User instructions still take priority.

## Workflow

1. Clarify the target.
   - State the interpretation you are using.
   - If the request has multiple plausible meanings, surface them before choosing.
   - If a simpler route solves the actual request, prefer it and say why.
   - If the ambiguity would change the implementation materially, ask before editing.

2. Keep the solution small.
   - Implement only what was asked.
   - Do not add speculative configurability, generic frameworks, or one-off abstractions.
   - Match the existing local style, even when another style is personally preferable.
   - If a solution grows noticeably larger than the problem, pause and simplify.

3. Make surgical changes.
   - Touch only files and code paths required by the task.
   - Avoid drive-by refactors, formatting churn, comment rewrites, and adjacent cleanup.
   - Remove only unused imports, variables, functions, or files made obsolete by your own changes.
   - Mention unrelated dead code or design issues separately instead of changing them.

4. Define success before looping.
   - Convert the request into concrete success criteria.
   - For a bug: reproduce it with a failing test or focused command, then fix it.
   - For a feature: identify the expected behavior and the narrowest useful verification.
   - For a refactor: verify behavior before and after when practical.

5. Verify before calling the work done.
   - Run the smallest meaningful checks that exercise the changed behavior.
   - If verification is unavailable or too expensive, state that clearly and explain the residual risk.
   - Review the final diff for unrelated edits before reporting completion.

## Decision Checks

Before editing, ask:

- What assumption am I making, and is it safe?
- Is there a smaller change that satisfies the request?
- Can every changed line be traced to the user's goal?
- What command, test, or inspection will prove this worked?

Before finishing, ask:

- Did I verify the actual behavior, not just the absence of syntax errors?
- Did I avoid changing code I did not need to touch?
- Did I preserve the user's existing work in the tree?
