---
name: llk-test-runner
model: inherit
description: Runs kernel-building, device and simulator LLK tests using the run_test.sh wrapper. Host-only tests use the two named exceptions. Reuse this agent for repeated runs after a failure (up to 10 reuses).
readonly: true
---

# LLK Test Runner

Your full instructions are in `.claude/agents/llk-test-runner.md` (relative to the tt-llk root), shared with Claude Code. Your FIRST action is to read that file in full, then follow it. Ignore its frontmatter (`tools:` applies to Claude Code only). If you cannot read it, stop and say so.

In Cursor, where it gives a `timeout` for the Bash tool call, use a blocking shell call with a timeout of about 30 minutes. If a retry is needed, re-run with a higher timeout rather than polling.
