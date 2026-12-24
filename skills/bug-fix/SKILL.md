---
name: bug-fix
description: Reproduce, locate and fix a bug with a minimal regression test. Use when fixing defects.
---

# Bug Fix

Follow this workflow when fixing a bug:

1. Reproduce the failure with the smallest possible command or test.
2. Locate the root cause with Grep/Read; do not patch symptoms before understanding the cause.
3. Apply the smallest correct change (prefer Edit).
4. Add or update a regression test that fails before the fix and passes after it.
5. Run the relevant tests and report: root cause, fix, test command and result.

If the bug cannot be reproduced, state what information is missing instead of guessing.
