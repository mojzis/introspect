# MCP server

Introspect exposes its data to Claude Code (or any MCP client) as tools and
prompts, so you can ask questions about your own conversation history in natural
language.

At connect time the server also sends an instructions blob orienting the client
on the schema — which relation to reach for, which tool beats hand-rolled SQL,
and the cost-attribution rules. A client with no other context about your logs
still knows where to start.

## Over stdio

```bash
introspy mcp
introspy mcp -d 7     # load 7 days instead of the default window
```

Starts an MCP server over stdio, for registering in a client's MCP config.
`-d` / `--days` sets how much history it loads (`0` = all); without it the
window comes from `INTROSPECT_DAYS`, else `INTROSPECT_REFRESH_WINDOW` (30 days).

Data loading runs in the background so initialization and tool discovery do
not wait for it. On a cold start, the first data call may say `Data loading`;
retry after the one-day preview is
published to receive an explicitly marked partial result. A warm compatible
database becomes available as a `warm snapshot` after its compatibility check;
data calls may report loading until then. The same
background lifecycle builds the selected target. After the preview it widens
the loaded window in stages (2 days, 4, 8 ... up to the target), each usable as
soon as it is published; the partial-data marker says how many days are loaded
so far (`loaded_days`). Results stop carrying the marker when the target window
reaches `ready`. The search index is built last, so `search_conversations`
matches by substring rather than BM25 rank for a short while after `ready`.
With `INTROSPECT_DAYS=0`, cold startup builds all history and publishes it as
ready directly; there is no one-day preview. Periodic refresh remains enabled
unless `INTROSPECT_REFRESH_INTERVAL_SECONDS=0`. That setting finishes the
startup build once, then leaves both automatic and manual refresh disabled;
`refresh_data` reports this and does not change the requested window.

If startup fails before any database is available, data tools and `refresh_data`
report `Data unavailable`, the failure cause, and `phase=failed`. Correct the
configuration and restart the standalone server; repeatedly retrying the tool
does not restart loading. If an authoritative rebuild fails after a preview or
warm snapshot is available, that snapshot remains readable and marked partial.

Run by hand in a terminal it prints one line to stderr confirming it is up and
waiting for a client, and Ctrl-C stops it with a matching line and exit code
130. Both lines are suppressed when stderr is not a terminal — the exit code is
unchanged — so a client that spawns the server sees nothing beyond the JSON-RPC
traffic on stdout.

## Over HTTP

The web server exposes the same tools and prompts at
`http://127.0.0.1:8347/mcp`.

## Tools

Nine hand-built tools, plus the ones generated per deterministic
[query template](#query-templates).

| Tool | Parameters | What it does |
|---|---|---|
| `search_conversations` | `query`, `limit`, `offset`, `cwd_prefix`, `role`, `since`, `session_id`, `require_all` | Full-text search across sessions (BM25 when available), with filters and pagination. |
| `get_session` | `session_id` | Fetch one session: metadata, a token breakdown with the estimated $ cost (total, split across input / output / cache write / cache read, and per model when the session used more than one), then the full conversation. A model with no entry in the pricing table bills $0 and is marked `[unpriced]`, so a missing rate doesn't read as a cheap session. |
| `recent_sessions` | `n` | List the most recent N sessions with metadata. |
| `tool_failures` | `command_prefix`, `limit` | List failed tool calls, optionally filtered by tool-name prefix. |
| `tool_failure_rate` | `limit`, `since`, `min_calls` | Rank tools by failure *rate* and count. `min_calls` suppresses low-N noise. Generated from the query-template registry. |
| `cache_ttl_choice` | `limit`, `since`, `sidechain` | Would a 1h or 5m prompt-cache TTL have been cheaper, per project? Replays every request under both policies and reports the margin — a thin margin comes back as "either" rather than a recommendation. Ask this here rather than inferring it from cache-miss waste, which cannot answer it. Generated from the query-template registry. |
| `tool_search_sessions` | `limit`, `since` | Sessions ranked by the tokens `ToolSearch` loads of deferred tool definitions added to context, with re-read tokens, unsized loads and the servers involved. Generated from the query-template registry. |
| `tool_search_tools` | `limit`, `server`, `since` | Per deferred tool: measured size and how it was measured, loads, keyword-search loads, tokens, re-reads and loads never followed by a call. Generated from the query-template registry. |
| `mcp_output_tools` | `limit`, `server`, `since` | Per MCP tool: calls, errors, and the characters of text its results returned to the model — total, min, median, mean and max, plus image blocks. Generated from the query-template registry. |
| `expensive_sessions` | `limit`, `since` | Sessions ranked by cost with a `[pareto]` marker on the rows that together make 80% of spend, plus cost split, spend shape, subagent flag, and commands used. Mirrors the web Cost Overview Pareto table. |
| `run_sql` | `sql`, `limit` | Execute one read-only `SELECT` query. Capped at 500 rows / 64 KB / 20 s. |
| `describe_schema` | — | List relations available to `run_sql` with their columns; a `-- note` explains columns whose meaning isn't obvious from the name (such as `tool_calls.result_chars`). Call it before writing SQL. |
| `list_query_templates` | `kind` | Render the curated SQL cookbook — see [below](#query-templates). |
| `refresh_data` | `window` (optional) | Wake the refresh loop and wait for the rebuild. `window` accepts `1`, `7`, `30`, `month`, `0` (all data), or a positive custom day count. The result includes the shared phase, target, database (preview/snapshot/authoritative), stage, and candidate-count contract. Available in both embedded HTTP and standalone stdio servers. |

`run_sql` accepts exactly one `SELECT` statement (`WITH` and DuckDB's
FROM-first form count as one). Writes, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`,
`SET`, `COPY`, multi-statement scripts, and functions that read outside the
database (`read_csv`, `read_text`, `glob`, `sqlite_scan`, …) are rejected. Its
connection has filesystem, network and extension access disabled and its
configuration locked, so the engine refuses those independently of the
validator — which matters here, because the logs `run_sql` reads are full of
untrusted text that could ask a model to try exactly that.

Every call is bounded at 500 rows, 64 KB of output, 200 characters per cell,
8 KB of SQL text, and a 20 s wall clock. The caps are measured against the
*serialized* value, so a LIST, STRUCT, MAP or BLOB cell counts for what it will
weigh in the rendered table rather than as one opaque object. A truncated
result names every cap that fired on its last line. The cell cap only shortens
values — seeing it there means every row is present but some were too wide, so
re-running with a smaller `limit` will not help; select narrower columns or
`substr()` instead. See [the SQL guard](../architecture.md#read-only-sql-guard-sql_querypy)
and [Security](../security.md).

## Query templates

`list_query_templates` renders a cookbook of curated SQL investigations. Each
entry shows the question it answers, its `$named` parameters, the SQL itself,
and a note carrying the non-obvious schema knowledge needed to adapt it (dedup
rules, what a flag column actually means). They are **starting points to adapt**,
not canned answers.

| Template | Kind | Question |
|---|---|---|
| `expensive_sessions` | deterministic | Which sessions cost the most? |
| `tool_failure_rate` | deterministic | Which tools fail most, by rate and count? |
| `cache_ttl_choice` | deterministic | Which prompt-cache TTL should I set — 5m or 1h? |
| `tool_search_sessions` | deterministic | Which sessions put the most deferred-tool definitions into context through ToolSearch? |
| `tool_search_tools` | deterministic | Which deferred tools cost the most context when loaded, and are they used afterwards? |
| `mcp_output_tools` | deterministic | Which MCP tools return the most text to the model, and how big is a typical result? |
| `session_cost_tail` | exploratory | For one session, where does cumulative cost decouple from progress? |
| `first_prompt_triggers` | exploratory | What did each opening prompt reference and trigger? |
| `topic_to_cost` | exploratory | Sessions about a topic, ranked by cost. |

A `deterministic` template ("one fixed query answers this") is also registered
as an MCP tool that binds params and executes the registry SQL directly — check
the tool list first. The exception is `expensive_sessions`: the hand-built tool
of that name is richer than the template, so it takes precedence and no tool is
generated. An `exploratory` template ("the value is in adapting and following
threads") becomes a prompt instead.

Filter with `kind="deterministic"` or `kind="exploratory"`. See
[the registry](../architecture.md#query-template-registry-query_templatespy)
for how to add one.

## Prompts

Three MCP prompts, one per exploratory template. Each expands into a single seed
message built from that registry entry — its question, canonical SQL, and note —
plus follow-ups specific to the investigation. The seed is a starting point to
adapt; nothing in it is a finished answer.

| Prompt | Arguments | Use it when |
|---|---|---|
| `session_cost_tail` | `session_id` | One session cost far more than it should have and you want to find *where* it went wrong. Seeds a cumulative-cost walk over the session's turns and asks for the inflection point, then for `get_session` on what happened around it. |
| `first_prompt_triggers` | `project`, `limit` | You want to improve how you *open* sessions. Seeds the per-session trigger rollup and asks you to correlate prompt wording with what actually loaded — the sessions with zero referenced paths and zero skills are the ones that started blind. |
| `topic_to_cost` | `query`, `limit` | "How much did the auth refactor cost me?" Seeds a substring match over the search corpus joined to cost, and points at `search_conversations` (BM25) first for better relevance. |

Prompts seed an investigation; tools return an answer. Reach for a prompt when
the interesting part is the judgment call, not the query.

## Dedicated agent sessions

`introspy claude` and `introspy codex` launch a coding agent wired to the HTTP
MCP endpoint for one session only.

```bash
introspy claude
introspy claude -d 1                      # fastest start: today only
introspy claude -- --model opus --resume
introspy claude -- -p "what are the most expensive sessions"

introspy codex
introspy codex -- --model gpt-5.4
introspy codex -- "what are the most expensive sessions"
```

Both:

- **Start the server if needed.** If nothing is listening on the target port,
  `introspy serve` is launched in the background (log at
  `~/.introspect/serve.log`) and stopped again when the agent exits. A server
  that was already running is never touched. Pass `--keep-server` to leave an
  auto-started server up. `-d` / `--days` (default 10, `0` = all) sets how much
  history that server loads; it has no effect on a server that was already
  running. The agent starts as soon as the most recent day is loaded, and the
  remaining days arrive in the background.
- **Change nothing on disk.** The MCP config is passed inline to `claude` and as
  command-line configuration overrides to `codex`. Neither your Claude Code
  settings nor your Codex configuration is modified; the server is registered
  for that session only.
- **Inject session instructions.** The same text goes in as Claude Code's
  appended system prompt and as Codex's developer instructions: this session is
  for analyzing conversation logs, so prefer the `mcp__introspect__*` tools over
  reading `~/.claude/projects` JSONL directly — the relations already handle
  session stitching, cost attribution, and project resolution. It names
  `expensive_sessions` for ranked cost analysis, `cache_ttl_choice` for the
  5m-vs-1h TTL question, and `tool_search_sessions` / `tool_search_tools` for
  what `ToolSearch` loads added to context, `mcp_output_tools` for how much
  text MCP calls returned, and tells the agent to call
  `describe_schema` before writing SQL and `list_query_templates` for starting
  points. `tests/test_cli.py` fails if a registered tool goes unmentioned there.
- **Pre-grant one permission.** For Claude Code, the rule `mcp__introspect`
  covers every tool on the server, so a log-analysis session doesn't prompt on
  each query. Nothing else is pre-approved.

Anything after `--` is forwarded verbatim to the underlying CLI. Use `--` to
separate Introspect's own options (`--port`, `--host`, `--keep-server`) from the
ones meant for the agent.

## What the MCP server does not do

- It cannot modify your logs. Every tool is read-only, and `refresh_data` only
  rebuilds the derived DuckDB. It builds a sidecar and promotes it atomically;
  a failed build leaves the previous preview or snapshot available. The web
  button is non-blocking; the MCP call waits up to its bounded timeout and
  reports `complete`, `unchanged`, `still running`, or `failed` together with
  the current lifecycle contract.
- `run_sql` is not a DuckDB shell — one `SELECT` statement, 500 rows maximum,
  no filesystem or network access, 20 s of wall clock. For larger result sets
  from a notebook, use the [SQL API](sql-api.md).
- It serves no data over the network beyond the loopback interface it is bound
  to, and makes no outbound calls.

For the relations these tools query, see [Architecture](../architecture.md) and
[JSONL schema](../schema.md).
