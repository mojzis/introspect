---
kind: fixed
---

`introspy serve` and `introspy materialize --days` no longer run out of memory on a large log history. With a limited time window they now read only the log files modified inside that window instead of the whole history, and reserve far less memory per CPU core. A log file with a single line over about 128 MB is now skipped.
