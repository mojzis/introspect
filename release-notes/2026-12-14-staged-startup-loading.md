---
kind: changed
---

`introspy claude`, `introspy codex` and `introspy mcp` now start much faster on a large log history. The most recent day is ready in seconds, older days load in the background in widening steps, and the search index is built last, so search matches by substring for a short while after startup. All three accept `-d` / `--days` to choose how much history to load.
