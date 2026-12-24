---
name: code-review
description: Structured code review checklist for bugs, safety, performance and tests. Use when the user asks for a review.
allowed-tools: Read, Grep, Glob
---

# Code Review

When asked to review code, follow this checklist and report findings ordered by severity:

1. **Correctness**: edge cases, off-by-one errors, error handling, mutable default arguments.
2. **Safety**: path traversal, injection, unsafe deserialization, secrets in code, unhandled exceptions.
3. **Concurrency**: shared state without locks, asyncio blocking calls, race conditions.
4. **Performance**: unnecessary O(n^2) loops, repeated I/O, missing caching.
5. **Tests**: missing regression tests for changed behavior.

For each finding include `file:line`, severity (high/medium/low), and a concrete fix.
End with a short verification checklist. Do not modify files unless explicitly asked.
