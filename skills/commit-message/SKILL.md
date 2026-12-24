---
name: commit-message
description: Produce a conventional commit message (type(scope): summary) from a diff. Use when writing commits.
---

# Commit Message

Generate a conventional commit message with this format:

```
<type>(<optional scope>): <short imperative summary>

<body: why the change was made, max 3 bullet points>
```

Types: feat, fix, refactor, perf, test, docs, chore, build, ci.
Rules:
- Summary <= 72 characters, imperative mood, no trailing period.
- Body focuses on motivation and behavior changes, not a file-by-file list.
- Do not invent changes; inspect the diff first.
