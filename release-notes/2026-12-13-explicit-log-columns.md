---
kind: fixed
---

`introspy materialize`, `stats` and `serve` no longer fail with `Referenced column "timestamp" not found` (or run out of memory) on recent Claude Code logs. The `raw_data` table now has a fixed set of columns, and top-level log fields outside that set are no longer available in it.
