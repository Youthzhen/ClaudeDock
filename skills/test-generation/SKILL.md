---
name: test-generation
description: Design focused unit and integration tests with clear arrange/act/assert sections. Use when adding tests.
---

# Test Generation

When generating tests:

1. List behaviors and edge cases first (normal, boundary, error, concurrency).
2. Use the project's existing test framework and conventions.
3. Each test asserts one behavior, has a descriptive name, and is deterministic.
4. Mock external services (LLM, network, filesystem outside tmp_path) instead of calling them.
5. Run the tests and report the exact command plus pass/fail counts.

Avoid excessive snapshot assertions and avoid tests that only assert that code runs.
