# Configuration

Introspect is configured through environment variables. Everything the code
reads is listed below; `tests/test_docs_drift.py` fails if `src/` grows an
`INTROSPECT_*` variable that this page doesn't mention.

## Environment variables

| Variable | Default | Read by | Description |
|---|---|---|---|
| `INTROSPECT_DB_PATH` | `~/.introspect/introspect.duckdb` | CLI, web app, stdio MCP, update check | Database file location. |
| `INTROSPECT_JSONL_GLOB` | `~/.claude/projects/**/*.jsonl` | web app, stdio MCP | Glob for Claude Code conversation logs. |
| `INTROSPECT_CODEX_GLOB` | `~/.codex/sessions/**/*.jsonl` | web app, stdio MCP | Glob for Codex CLI rollout logs. A missing directory or non-matching glob is a silent no-op. |
| `INTROSPECT_DAYS` | resolved from `INTROSPECT_REFRESH_WINDOW` | web app, stdio MCP | Days of history to load (`0` = no limit). `serve` / `devserve` / `mcp` set it from `-d`, and `claude` / `codex` pass their `-d` to the server they start; it takes precedence over the window picker on startup. A positive custom value remains selectable as `<N> days (CLI)`. |
| `INTROSPECT_REFRESH_WINDOW` | `30` | web app, stdio MCP | Window-picker token: `1`, `7`, `30`, or `month` (calendar-month-to-date). The refresh controls also accept a numeric target (`0` = all data, positive values = custom days). An unrecognized value logs a warning and falls back to the default. |
| `INTROSPECT_REFRESH_INTERVAL_SECONDS` | `600` | web app, stdio MCP | Background refresh poll interval; `0` runs the startup authoritative build once and disables subsequent polling and manual refresh. |
| `INTROSPECT_RESOLVE_PROJECTS` | `1` | web app, stdio MCP | When `0`, skip git worktree resolution for project names. Set by `serve --no-resolve-projects`. |
| `INTROSPECT_HOST` | unset | set by `serve`, read by the web app | The address the server bound to. Gates the [SQL API](usage/sql-api.md) and the loopback `Host` allowlist — see below. |
| `INTROSPECT_SQL_API` | unset (on, loopback only) | web app | Set to `off` to force-disable the SQL API even on loopback. |
| `INTROSPECT_DB_MEMORY_LIMIT` | ~25% of available RAM, capped at 2 GB | every read connection | DuckDB `memory_limit` for the hardened read connection (e.g. `1GB`). See [Security](security.md#resource-bounds). |
| `INTROSPECT_DB_THREADS` | half the CPU cores (min 1) | every read connection | DuckDB `threads` for the hardened read connection. |
| `INTROSPECT_SQL_TIMEOUT_SECONDS` | `30` | `POST /api/query` | Wall-clock budget per HTTP SQL API query. Non-numeric or non-positive falls back to the default — the timeout cannot be switched off. |
| `INTROSPECT_MCP_SQL_TIMEOUT_SECONDS` | `20` | MCP `run_sql` | Wall-clock budget per `run_sql` call. Same fallback rule. |
| `INTROSPECT_DEBUG` | unset (off) | web app | Set to `1` (or `true` / `yes` / `on`) to include the traceback in the [error response](usage/web-ui.md#error-handling) shown in the browser. Ignored unless the bind is loopback, like the SQL API. `devserve` sets it; `serve` never does. Tracebacks are written to the server log either way — see [Security](security.md#http-boundary). |
| `INTROSPECT_VERSION_CHECK` | unset (on) | update check | Set to `off` (or `0` / `false` / `no`) to disable the [update check](#update-check) — the network call and the nag. |
| `INTROSPECT_VERSION_CHECK_INTERVAL` | `86400` | update check | Seconds between PyPI checks. Escape hatch for testing; a non-numeric or non-positive value falls back to the default. |

`serve` writes `INTROSPECT_DAYS`, `INTROSPECT_HOST`, and (with
`--no-resolve-projects`) `INTROSPECT_RESOLVE_PROJECTS` into the environment
before handing off to uvicorn, so the app's lifespan sees the flags you passed
on the command line.

## SQL API gating

`INTROSPECT_HOST` is how the CLI tells the app which address it bound to. The
app exposes the local [SQL API](usage/sql-api.md) only when that host is
loopback (`127.0.0.0/8`, `::1`, `localhost`) **and** `INTROSPECT_SQL_API` is
not `off`.

The check fails closed: if `INTROSPECT_HOST` is unset — for example when the
app is launched under bare `uvicorn` instead of `introspy serve` — the host is
not *known* to be loopback, so the API stays disabled and `/api/query` and
`/api/schema` return 404.

A loopback bind is only the first of several layers. `Host` and `Origin`
checks, a required `X-Introspect-Client` header, and a locked-down DuckDB
engine sit behind it — see [Security](security.md).

`INTROSPECT_HOST` also decides whether the loopback `Host` allowlist is
enforced. On a loopback bind it is, which is what blocks DNS rebinding. On a
deliberate non-loopback bind (`serve --host 0.0.0.0`) it is not — the UI has
to answer to whatever hostname a colleague types — and the SQL API is disabled
there anyway.

## Update check

Introspect distributed via `uvx introspy` and `uv tool install introspy` does
not auto-update, so it can quietly tell you when a newer release is out. On
interactive commands (never on `mcp`, never when output is piped or `CI` — or
another CI marker such as `GITHUB_ACTIONS` — is set) it may print a single line
to **stderr**:

```
introspy 0.3.0 is available (you have 0.2.3) — run: uvx introspy@latest  |  uv tool upgrade introspy
```

**What leaves your machine.** To learn the latest version, a short-lived
background thread makes one plain `GET` to the public PyPI JSON endpoint
(`https://pypi.org/pypi/introspy/json`). That request carries **no query
parameters, no identifiers, and no telemetry** — the only thing PyPI/Fastly can
infer is that some machine asked for the `introspy` release metadata. Your
conversation logs never leave your machine; this is the sole network call
Introspect ever makes, and it is informational only — Introspect never
self-updates. The result is cached under `~/.introspect/version_check.json` and
re-checked at most once a day. Set `INTROSPECT_VERSION_CHECK=off` to disable the
check, the network call, and the nag entirely.

## Resource limits

Read connections open with a `memory_limit`, a `threads` cap, and a bounded
temp directory under `~/.introspect/duckdb-tmp`, then lock the configuration so
a query cannot raise them with `SET`. The memory limit is derived from
available RAM at startup (about 25%, never more than 2 GB) and is fixed for the
process lifetime — DuckDB refuses a second connection to a file whose instance
was opened with different settings, so the value cannot be recomputed
per-request.

Set `INTROSPECT_DB_MEMORY_LIMIT` / `INTROSPECT_DB_THREADS` to override. An
unusable value logs a warning and falls back to the derived default rather
than failing every request — these are applied in the request middleware, so a
typo would otherwise 500 the whole UI.

Exceeding the memory limit surfaces as a normal error naming the budget; it
does not take the server down.

Read connections also set `preserve_insertion_order = false`, which saves
memory the read path has no use for. Every relation the UI shows is explicitly
ordered, but it does mean an ad-hoc query of your own — through
[`introspy query`](usage/cli.md), the [SQL API](usage/sql-api.md), or MCP
`run_sql` — is not guaranteed to return rows in input order unless you write an
`ORDER BY`.

## Refresh behaviour

On startup the web and standalone stdio MCP servers materialize the JSONL logs
into DuckDB tables. The stdio transport answers initialization and tool discovery
while loading runs in the background. When
`INTROSPECT_REFRESH_INTERVAL_SECONDS > 0`, a background task polls the JSONL
file mtimes and rebuilds into a sidecar database, then atomically swaps it over
the live one. With a limited time window a rebuild reads only the log files
modified inside that window (plus a one-day margin). Whatever the window, a
log file containing a single line longer than about 128 MB is skipped with a warning.
The manual "Refresh now" button and the `refresh_data` MCP tool can wake the
loop early.

Startup is progressive: for a bounded target without a compatible existing
database, the server first publishes a bounded one-day **preview**; with one,
it serves the prior database immediately as a **warm snapshot**. The refresh
indicator labels these states, and reports a failed authoritative rebuild
while keeping the available preview or snapshot usable. From a preview, the
load then widens in stages, most recent history first: 2 days, 4, 8 and so on,
doubling until the next step would land within a quarter of the target, then
the target itself. Each stage replaces the previous one atomically and is
usable at once; the indicator and the MCP tools report how many days are
loaded. A warm snapshot skips the stages and is replaced by the target window
in one build.

The full-text search index is the slowest part of a build, so the preview and
the staged builds leave it out and it is added once the target window is in
place. Until then search works, but by plain substring match rather than
ranked BM25. This applies to a warm start too: the build that replaces the warm
snapshot is published without the index, so ranked search drops to substring
matching from that swap until the index follows. If adding the index fails,
search stays on substring matching until the next refresh. Later periodic and
manual refreshes build the index with the data.
With
`INTROSPECT_DAYS=0`, cold startup loads all data and publishes an authoritative
`ready` database directly, without a partial preview. Setting
`INTROSPECT_REFRESH_INTERVAL_SECONDS=0` still completes the startup build but
disables subsequent polling and manual refresh in both servers.

The **window picker** scopes materialization to `1`, `7`, or `30` days, or the
current calendar month. Changing it forces a rebuild on the next tick. A
positive numeric `INTROSPECT_DAYS` value takes precedence over
`INTROSPECT_REFRESH_WINDOW` at startup; the picker shows it as a custom
`<N> days (CLI)` window and the authoritative build uses that number of days.
`INTROSPECT_DAYS=0` means all data and is shown as an `All data` custom target.
The indicator announces preview, warm-snapshot, loading, ready, and failed
states to assistive technology while the database remains available during a
background build.
