# Introspect

Explore Claude Code (and Codex) conversation logs via CLI, web UI, MCP server.

## Architecture

- `db.py` — DuckDB schema over `~/.claude/projects/**/*.jsonl`; materialized at server startup, lazy views as fallback. The drop-list at the top of `materialize_views()` is the canonical relation list
- `codex.py` — Codex rollout-log transcoder; rows land in `codex_raw_messages` and `UNION ALL BY NAME` into `raw_messages`, tagged `provider` / `harness`; session-meta naming/context lands in `codex_session_metadata`
- `refresh.py` — progressive preview/warm-snapshot startup (staged: `next_load_step` doubles the day window toward the target, search index added last) + background sidecar rebuild loop; `RefreshTarget` / `LoadingState` are the shared lifecycle contract for picker targets (`1`/`7`/`30`/`month` or numeric days, with `0` for all data)
- `pricing.py` — model pricing as Python `Rates` + DuckDB `CASE` SQL; five rates per model (input, cache_write_5m, cache_write_1h, cache_read, output). Unknown models bill $0
- `cache_ttl.py` — the single prompt-cache-break detection rule (`cache_requests` view) plus the 5m-vs-1h counterfactual and its rollups; verify with `introspy cache-ttl --verify`
- `tool_search.py` — the one ToolSearch measurement rule: context growth after a call that was its request's only tool call, requests ordered per log *file* (subagents share a session id); `tool_search_calls` → `tool_schema_tokens` (per-tool sizes from measured calls) → `tool_search_loads` (tokens per loaded tool). The schema text is never in the logs
- `sql_fragments.py` — shared SQL building blocks (cost / tool / file / command / skills / context-loads / ToolSearch / MCP output rollups)
- `query_templates.py` — one registry of curated SQL investigations, leaf module; `kind` fans out to three adapters (cookbook tool, deterministic MCP tools, MCP prompts)
- `sql_query.py` — shared SQL guard for MCP `run_sql` and the HTTP SQL API: `validate_read_only_sql` (one `SELECT`, via `duckdb.extract_statements`, plus a function denylist), `execute_bounded` (wall clock / rows / bytes / cell width), `is_loopback_host`. The **engine config**, not this module, is the boundary — see `docs/security.md`
- `db.connect_read_hardened()` — the single read-only connection factory. `enable_external_access=false` + `lock_configuration=true` + memory/thread/temp caps. `LOAD fts` must precede the disable; the SETs must be skipped on an already-locked instance. Never open a read-only connection to the main DB anywhere else — `tests/e2e/test_sql_hardening.py` fails the build if you do (DuckDB rejects a second connection with a different config)
- `version_check.py` — once-a-day PyPI update check + stderr nag
- `projects.py` — git worktree-aware `cwd` → canonical project
- `search.py` — FTS via BM25, ILIKE fallback; query paths ask `fts_ready()` (extension loaded *and* index built), since startup previews ship `search_corpus` without the index
- `api/handlers/query.py` — local-only `POST /api/query` + `GET /api/schema` JSON SQL API; gated on `app.state.sql_api_enabled` (loopback bind only, set in `main.py` lifespan from `INTROSPECT_HOST`, fails closed)
- `api/errors.py` — the single error-response policy: `HTTPException`, validation errors and unhandled exceptions become an HTMX fragment, a full page, or JSON, always with the real status code
- `api/main.py` — three middlewares: `db_middleware` (per-request hardened read connection), `host_guard` (loopback `Host` allowlist `ALLOWED_HOSTS`, enforced only when `host_allowlist_applies(bind_host)` — hand-rolled, *not* Starlette's `TrustedHostMiddleware`, because the allowlist depends on the bind host the lifespan reads), `local_api_guard` (`Origin` + `X-Introspect-Client` on `/api/query` / `/api/schema` / `/mcp`). **Never** add `CORSMiddleware`
- `api/routes.py` → `api/handlers/<name>.py` → `templates/<name>.html`
- `api/handlers/_helpers.py` — shared: `parent(request)`, `conn(request)`, pagination, sort allowlists; re-exports SQL fragments
- `mcp/` — FastMCP tools + prompts over stdio or mounted on FastAPI; `_register.py` wires the query-template registry; `refresh_bridge.py` exposes the embedded `app.state` or standalone lifecycle state to stateless tools. Standalone startup loads in the background; data tools wait for the first snapshot and mark results partial until ready
- `cli.py` — Typer commands

## Key Patterns

- **Adding a page**: handler in `handlers/`, route in `routes.py`, template, tests in `tests/routes/`
- **DB access**: `request.state.conn` (read-only, per-request), `json_extract()` for JSON fields, `# noqa: S608` for dynamic SQL
- **Pagination**: 1-based, fetch `size+1` to detect next page. The session-detail Messages tab is the exception: it windows in SQL by block ordinal via `MessageWindow` / `_resolve_message_window()` (`handlers/sessions.py`), and deep links pass `?focus=<uuid|tool_use_id>` so the page holding an anchor renders
- **HTMX**: `parent(request)` selects `base.html` (full) vs `partial.html` (fragment); both go through `is_htmx(request)` — the one place `HX-Request` is read
- **Errors**: never return 200 for a failure. `api/errors.py` holds the whole policy — an HTMX request gets `_error.html` retargeted to `#errors` (`HX-Reswap: beforeend`, so the original target survives), a plain request gets `error.html`, `/api/*` and `/mcp` keep their JSON. Tracebacks are always logged, and only rendered under `INTROSPECT_DEBUG` on a loopback bind. `base.html` refuses to swap any error response lacking `X-Introspect-Error-Rendered`. A panel that degrades to an inline notice (`chart_error`, the tokenscape/trajectory/subagents tab fallbacks) is a successful request, not a failure — leave those at 200
- **Charts**: build `plotly.graph_objects.Figure` server-side, style with `nolegend.activate()`, embed JSON for `Plotly.newPlot` (see `/python-review` skill `nolegend`)
- **Cache breaks**: never re-derive a TTL threshold — read `cache_requests` (`cache_miss`, `gap_recoverable`, `gap_unrecoverable`). Waste is capped at 1h gaps; anything longer is a break no setting recovers
- **Ad-hoc SQL**: never hand-roll validation or execution for `run_sql` / `/api/query` — both go through `validate_read_only_sql` then `execute_bounded`, and the API wraps the latter in `asyncio.to_thread` (blocking `db.execute` on the event loop freezes the UI, MCP and refresh together)
- **Cost SQL**: reuse `SESSION_COST_SUBQUERY` / `session_cost_subquery_filtered()` from `sql_fragments.py` for per-session rollups, and `COST_EXPR_SQL` (or one of its `*_COST_SQL` components) when you need per-row cost — never hand-roll cost math in handlers. The legacy cache_creation fallback lives inside those expressions and must be applied per row: folding it into an aggregate drops legacy tokens whenever the same model also logged a modern record
- **Adding a query template**: append to `QUERY_TEMPLATES`, then add the matching adapter — `deterministic` → `deterministic_tool_fns` in `_register.py` (or a hand-registered tool of the same name, which shadows the generated one, as `expensive_sessions` does); `exploratory` → a fn in `mcp/prompts.py` plus `exploratory_prompt_fns`. `_wire_template_adapters()` raises on either half missing
- **Materialization**: `materialize_views()` runs on web and standalone MCP startup and rebuilds derived tables (incl. `session_stats`, `assistant_message_costs`, `session_messages_enriched`, `session_context_loads`); CLI commands call `ensure_materialized()` so they share the on-disk DB
- **Relations** (`db.py`): `raw_data`, `codex_raw_messages`, `codex_session_metadata`, `raw_messages`, `project_map`, `logical_sessions`, `assistant_message_costs`, `tool_calls`, `session_messages_enriched`, `conversation_turns`, `session_titles`, `message_commands`, `session_context_loads`, `file_reads`, `file_writes`, `tool_search_calls`, `tool_schema_tokens`, `tool_search_loads`, `session_stats`, `cache_requests`, `session_cache_ttl`, `search_corpus`, `materialize_meta`
- **Docs**: user-facing docs live in `docs/` (published); planning notes go in `docs/plans/` (excluded from the build). `tests/test_docs_drift.py` fails when a command, env var, relation, MCP tool/prompt, template, or route isn't mentioned in the docs; security-relevant behaviour belongs in `docs/security.md` — fix the docs, don't weaken the test. Regenerate the CLI reference with `uv run poe docs-cli`

## Test Fixtures (`conftest.py`)

`make_user_message()`, `make_assistant_message()`, `write_jsonl()`, `glob_pattern()`. Route tests use `_patched_client()` context manager (defined in `tests/routes/conftest.py`).

## Commands

- `uv run introspect query "SELECT ..."` — ad-hoc SQL against the relations (use this to study real data; `introspect tables` lists them)
- `uv run poe check` — run lint, typecheck, vulns, then tests
- `uv run poe fix` — auto-format and fix lint issues
- `uv run poe test` — run tests only
- `uv run poe check-all` — run all checks including dead-code and unused-deps
- `uv run poe docs-cli` — regenerate `docs/usage/cli-reference.md` from `--help`
- `uv run mkdocs build --strict` — build the docs site (needs `uv sync --group docs`)
- `uv run poe worktree <branch>` — create `~/worktrees/introspect-<branch>` from a fresh `origin/main` (fetches, branches, copies `.claude/settings.local.json`, runs `uv sync`). See `scripts/worktree.sh`.
- `level=minor uv run poe release` — bump the version (default `patch`), commit, tag `v<version>`, push; the tag triggers the PyPI publish. `level` is an env var, so it must precede the command. See [docs/development.md](docs/development.md#releasing-a-new-version).

## Worktrees

User keeps worktrees under `~/worktrees/introspect-<branch>`. To set one up, ask: "set up a worktree for `<branch>`" and Claude will run `poe worktree <branch>`. The DuckDB at `~/.introspect/introspect.duckdb` is shared across worktrees (reads fine; avoid concurrent writes/refreshes).

## Toolbox

Six aesop tools ship as dev dependencies (`madoqua`, `gerenuk`, `biston`,
`zorilla`, `pycoati`, `ty-find`). Each documents itself — run
`uv run <tool> guide` first and follow its conventions rather than guessing at
flags (`uv run madoqua guide tune`, `uv run zorilla guide triage`, ...).
Call every tool as `uv run <tool>`; ty-find's binary is `tyf`.

### On every commit — `madoqua`

`hooks/pre-commit` (tracked) is the single hook; `core.hooksPath=hooks` points
git at it. madoqua acts only on staged `.py`/`.pyi` files — a commit without
one runs nothing and logs nothing. Configured under `[tool.madoqua]` in
`pyproject.toml`:

1. fix: `ruff check --fix`, `ruff format` on the staged files, re-staged
2. check, in parallel: `ruff check`, `ty check`, `biston scan --focus-args`
   (clone pairs involving a staged file), `zorilla check` (test smells in the
   staged test files), `gerenuk run` (only the tests the diff reaches; the
   whole suite when a non-Python file such as `pyproject.toml` changed)

Typical timing (`uv run madoqua stats`): ruff/ty/biston/zorilla finish in
well under a second; gerenuk is ~1–2 s of `tyf` round-trips plus the selected
tests, or ~55 s for a full parallel run. Bypass with `git commit --no-verify`;
skip one check for one run with `MADOQUA_SKIP="<step name>"`. A personal
overlay goes in `.git/hooks.local.toml` (not committed).

Differences from the hook this replaced: `ty check` is now staged-files only
(run `uv run ty check` for the repo-wide view — it is part of `poe check`),
and gerenuk diffs the *working tree* against `origin/main` (not `HEAD`, not the
index), so unstaged edits count and a branch that touched `pyproject.toml`
runs the full suite on every later commit that stages Python until it is
pushed.

Zorilla disposition (verified 2026-09-09): the pre-change scan reported 163
findings across 49 scanned test files (ZR004 78, ZR001 41, ZR002 18, ZR005
25, ZR003 1). The repaired scan reports 0 findings across the same 49 files;
`uv run zorilla stats .` reports 49 clean files and zero for ZR001–ZR008.
`ZR004.max_asserts = 6` is the only threshold tuning. Remaining deliberate
cases use narrow same-line, code-specific reasons for coherent response and
schema contracts, cleanup/polling, security corpus branching, and verified
synthetic literals. Fake filesystem rows use `/repo/`; real root routes and
the `/clear` command remain explicit test inputs. No rule or file is disabled,
and no broad `/` prefix or blanket ignore is allowed.

The tracked hook is exercised by `uv run madoqua install` and delegates staged
Python files to ruff, ty, biston, Zorilla, and Gerenuk. `uv run poe check`
runs repo-wide Zorilla before the tests; `check-all` does not include Zorilla,
so a green `check-all` or CI job must not be read as Zorilla coverage. Zorilla
is also available directly with `uv run zorilla check .` and
`uv run zorilla stats .`.

The test repairs cover deterministic multi-point sparkline output, a cache-write
fixture with a required contributor anchor, observed no-stop cleanup, a query
execution-entry signal plus SQL timeout and UI latency bounds, and refresh
mtime/rebuild/MCP completion events with bounded waits. Focused pytest and
controlled negative probes use disposable synthetic fixtures only; they do not
exercise real logs, a home database, cloud services, or private data. Functional
QA for standalone MCP startup remains the disposable script in `QA.md`:
`uv run python scripts/qa_mcp_startup.py` (five-second discovery, two-minute
overall bound). That QA covers the app startup path; the focused tests and
negative probes establish the repaired evidence contracts.

biston finds no clone pairs at the configured 0.75 threshold; `ty check` is
clean repo-wide.

### On demand

- `uv run tyf find <Symbol>` / `tyf show` / `tyf refs -t` / `tyf members` /
  `tyf list <file.py>` — **agents must use `uv run tyf` instead of grep for
  symbol definitions and references.** Reserve grep for string literals,
  config values, TODOs and non-Python files. A background daemon auto-starts
  (`uv run tyf daemon status`; `daemon stop` if results look stale)
- `uv run gerenuk impacted-tests` (= `poe impacted-tests`) — which tests the
  working-tree diff reaches, with the symbol chain; `--base <ref>` picks
  another base. `uv run gerenuk audit <file.py>` — symbols nothing references.
  `uv run gerenuk doctor` — check the `tyf` wiring
- `uv run biston scan --suggest .` / `biston scan --tests-only .` /
  `biston overview .` — clone detection beyond the staged files
  (`[tool.biston.scan]`: first-party code only, threshold 0.75)
- `uv run zorilla check .` (= `poe test-smells`, also in `poe check`) /
  `zorilla stats .` / `zorilla overview .` / `zorilla explain ZR004`
- `uv run pycoati . --format pretty` — periodic test-suite audit: scores every
  test for suspicion and hands you a ranked list plus a remediation ladder.
  Run it before a test cleanup session. **Never in the hook or CI.** It runs
  the suite with `--cov`, so pytest-cov must stay installed

### Fresh clone

```
uv sync --group docs        # docs group is optional; plain `uv sync` drops it
uv run madoqua install      # = poe setup; core.hooksPath is local config
```

### Refresh the toolbox

```
uv lock --refresh --upgrade-package madoqua --upgrade-package gerenuk --upgrade-package biston --upgrade-package zorilla --upgrade-package pycoati --upgrade-package ty-find && uv sync
```

(`--refresh` matters: without it uv may serve a cached index and miss a
release published minutes ago.)

## Stack

uv, ruff (lint/format), ty (type check), madoqua (commit hook), tyf (code search), gerenuk (test impact), biston (clone detection), zorilla (test-smell lint), pycoati (test-suite audit), pytest, poethepoet (task runner), mkdocs-material (docs)

## Notes

- ty is in beta — may produce false positives. Prefer `# ty: ignore[rule]` over blanket suppression.
- Pre-commit hook auto-fixes and restages files, then gates on ruff, `ty`, `biston`, Zorilla, and the tests the diff impacts. See "Toolbox" above.
- All user-facing features must have tests. When adding new routes, template variables, query parameters, or UI functionality, add corresponding tests in `tests/routes/`.
- **IMPORTANT**: After completing any task, you MUST run the `/python-review` skill to review all changes. Apply all 🔴 Must Fix and 🟡 Should Fix findings before marking work as complete.
- **IMPORTANT**: Then run the `/docs-review` skill to check the diff against `docs/`, `README.md`, and `CLAUDE.md`. Apply all 🔴 Must Fix findings before marking work as complete.

## Release notes

A change a user would notice adds one file to `release-notes/` in the same PR
(`YYYY-MM-DD-short-slug.md`, frontmatter `kind: added|changed|fixed|removed`, one or two
plain sentences). Run `uvx --from git+https://github.com/mojzis/relnotes relnotes guide` before writing one: it has the wording rules.
Dependency bumps, CI, refactors and tests get no note. `uvx --from git+https://github.com/mojzis/relnotes relnotes check` validates them.
The release workflow turns them into the GitHub release, the docs build into
`docs/release-notes.md` (generated, gitignored), and the aesop site shows them.
