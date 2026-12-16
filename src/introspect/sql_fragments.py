"""Shared SQL fragments used by both ``db.py`` (when materializing the
``session_stats`` rollup) and the FastAPI handlers (when querying).

These are pure SQL strings — no FastAPI / web layer imports — so keeping
them in a leaf module lets ``db.py`` import them directly without inverting
the layering (``db`` -> ``api.handlers._helpers`` -> ``db``).

``introspect.api.handlers._helpers`` re-exports the names below for
backwards compatibility with handler call sites.
"""

from introspect.pricing import (
    PRICING_CACHE_READ_RATE_SQL,
    PRICING_CACHE_WRITE_1H_RATE_SQL,
    PRICING_CACHE_WRITE_5M_RATE_SQL,
    PRICING_INPUT_RATE_SQL,
    PRICING_OUTPUT_RATE_SQL,
)

# Reusable SQL fragment for per-session tool counts.
TOOL_COUNTS_SUBQUERY = """(
    SELECT session_id, COUNT(*) AS tool_count
    FROM tool_calls GROUP BY session_id
) tc"""

# Built-in / meta commands that don't reflect real work — hidden from the UI.
OBVIOUS_COMMANDS: frozenset[str] = frozenset(
    {
        "/clear",
        "/compact",
        "/config",
        "/cost",
        "/doctor",
        "/exit",
        "/fast",
        "/help",
        "/init",
        "/listen",
        "/login",
        "/logout",
        "/model",
        "/quit",
        "/status",
        "/terminal-setup",
        "/vim",
    }
)

OBVIOUS_COMMANDS_SQL = "(" + ", ".join(f"'{c}'" for c in sorted(OBVIOUS_COMMANDS)) + ")"

COMMAND_LIST_SUBQUERY = (
    "(SELECT session_id,"  # noqa: S608
    " string_agg(DISTINCT command, ', ' ORDER BY command) AS commands"
    " FROM message_commands"
    f" WHERE command NOT IN {OBVIOUS_COMMANDS_SQL}"
    " GROUP BY session_id) cmd"
)

TOOL_COUNTS_WITH_ERRORS_SUBQUERY = """(
    SELECT session_id,
           COUNT(*) AS tool_count,
           COUNT(*) FILTER (WHERE is_error = 'true') AS failed_count
    FROM tool_calls GROUP BY session_id
) tc"""

# Reusable SQL fragments for per-session file metrics
# (backed by file_reads / file_writes views).
FILE_READS_SUBQUERY = """(
    SELECT
        fr.session_id,
        COUNT(DISTINCT fr.file_path) AS files_read,
        COUNT(DISTINCT fr.file_path) FILTER (
            WHERE fr.file_path NOT IN (
                SELECT DISTINCT fw.file_path FROM file_writes fw
                WHERE fw.session_id = fr.session_id
            )
        ) AS files_read_only,
        COUNT(DISTINCT fr.file_path) FILTER (
            WHERE NOT starts_with(fr.file_path, COALESCE(ls.cwd, ''))
        ) AS files_outside
    FROM file_reads fr
    JOIN logical_sessions ls ON fr.session_id = ls.session_id
    GROUP BY fr.session_id
) fr_agg"""

FILE_WRITES_SUBQUERY = """(
    SELECT session_id, COUNT(DISTINCT file_path) AS files_edited
    FROM file_writes GROUP BY session_id
) fw_agg"""

# Per-session count of Skill tool calls — covers both user-typed /name and
# model-auto-triggered skills (both emit a Skill tool_use).
SKILLS_INVOKED_ROLLUP_SQL = (
    "SELECT session_id, count(*) AS skills_invoked"
    " FROM session_messages_enriched"
    " WHERE kind = 'agent_tool_call' AND tool_name = 'Skill'"
    " GROUP BY session_id"
)

# Per-session rollup of harness-injected context loads (session_context_loads).
# Shared by the ``first_prompt_triggers`` query template and the ``/triggers``
# web page so the classification can't drift between them.
CONTEXT_LOADS_ROLLUP_SQL = (
    "SELECT session_id,"
    " bool_or(load_kind = 'claude_md') AS auto_loaded_claude_md,"
    " count(*) FILTER (WHERE load_kind = 'file_ref') AS n_auto_loaded_files,"
    " bool_or(load_kind = 'skill_listing') AS skill_menu_loaded"
    " FROM session_context_loads GROUP BY session_id"
)


# ---------------------------------------------------------------------------
# Hoisted cost-expression fragments — shared by the session-cost subquery
# and the spend-shape (R/W bar + sparkline) query so the math cannot drift.
# ---------------------------------------------------------------------------

# Legacy schema fallback: when the newer per-tier cache_creation fields are
# both zero, treat the raw cache_creation_tokens as 5m writes (Anthropic's
# historical default).
CACHE_WRITE_FALLBACK_SQL: str = (
    "(CASE WHEN cache_creation_5m = 0 AND cache_creation_1h = 0 "
    "THEN cache_creation_tokens ELSE 0 END)"
)

# Cache-read dollar cost for one assistant message row (pre /1e6 division).
CACHE_READ_COST_SQL: str = f"cache_read_tokens * ({PRICING_CACHE_READ_RATE_SQL})"

# Cache-write dollar cost for one assistant message row (pre /1e6 division).
# Includes the legacy fallback billed at the 5m rate.
CACHE_WRITE_COST_SQL: str = (
    f"cache_creation_5m * ({PRICING_CACHE_WRITE_5M_RATE_SQL})"
    f" + cache_creation_1h * ({PRICING_CACHE_WRITE_1H_RATE_SQL})"
    f" + {CACHE_WRITE_FALLBACK_SQL} * ({PRICING_CACHE_WRITE_5M_RATE_SQL})"
)

# Output-token dollar cost for one assistant message row (pre /1e6 division).
OUTPUT_COST_SQL: str = f"output_tokens * ({PRICING_OUTPUT_RATE_SQL})"

# Fresh (uncached) input-token dollar cost for one row (pre /1e6 division).
INPUT_COST_SQL: str = f"input_tokens * ({PRICING_INPUT_RATE_SQL})"

# Total per-row dollar cost (pre /1e6 division).
COST_EXPR_SQL: str = (
    f"{INPUT_COST_SQL}"
    f" + {OUTPUT_COST_SQL}"
    f" + {CACHE_READ_COST_SQL}"
    f" + {CACHE_WRITE_COST_SQL}"
)


def _build_session_cost_subquery(timestamp_where: str = "") -> str:
    """Assemble the per-session $ cost subquery, plumbing in the rate CASE strings.

    Reads from the deduped ``assistant_message_costs`` view and computes cost
    per row (so mixed-model sessions roll up correctly) — done in DuckDB
    rather than Python so the sessions list can ``ORDER BY cost_usd`` without
    materializing every assistant message.

    The ``CACHE_WRITE_FALLBACK_SQL`` term inside ``COST_EXPR_SQL`` covers
    the legacy schema where ``usage.cache_creation_input_tokens`` is set but
    the ``cache_creation.{ephemeral_5m,ephemeral_1h}_input_tokens``
    sub-fields are zero — bill those tokens at the 5m write rate
    (Anthropic's older default).  Every cost surface shares that one
    expression, so the fallback is applied per row and cannot drift between
    them.

    ``timestamp_where`` is spliced into the inner SELECT as a WHERE clause
    when non-empty. Trust contract: callers must pass only validated SQL
    (no user input) — used by the cost-overview portfolio panel to scope
    the per-session rollup to a chosen day or hour.
    """
    cost_expr = COST_EXPR_SQL
    where_clause = f" WHERE {timestamp_where}" if timestamp_where else ""
    sql = (
        f"(SELECT session_id, SUM(({cost_expr}) / 1000000.0) AS cost_usd "  # noqa: S608
        f"FROM assistant_message_costs{where_clause} GROUP BY session_id) sc"
    )
    return sql


def session_cost_subquery_filtered(timestamp_where: str) -> str:
    """Per-session cost subquery scoped to a timestamp predicate.

    Trust contract: ``timestamp_where`` MUST be built from validated inputs
    (e.g. parsed YYYY-MM-DD strings), never raw user input.
    """
    return _build_session_cost_subquery(timestamp_where)


SESSION_COST_SUBQUERY = _build_session_cost_subquery()


# --------------------------------------------------------------------------
# ToolSearch rollups over ``tool_search_calls`` / ``tool_search_loads``.
#
# The web pages and the MCP templates both read these, so "tokens",
# "re-read" and "unused" mean the same thing everywhere. ``condition`` is a
# trusted SQL predicate over ``session_id`` / ``called_at`` (columns both
# relations share); bind its values as ``$named`` parameters. None of the
# rollups orders or limits: callers add ``ORDER BY`` / ``LIMIT``.
# --------------------------------------------------------------------------

TOOL_SEARCH_LOAD_TOTALS_SQL = (
    "COUNT(*) AS loads, "
    "SUM(l.tokens) AS tokens, "
    "SUM(l.reread_tokens) AS reread_tokens, "
    "COUNT(*) FILTER (WHERE l.used_after = 0) AS unused_loads"
)


def tool_search_session_rollup_sql(condition: str = "TRUE") -> str:
    """One row per session with ToolSearch calls."""
    return f"""
WITH calls AS (
    SELECT
        session_id,
        COUNT(*) AS calls,
        COUNT(*) FILTER (WHERE mode = 'search') AS searches,
        MIN(called_at) AS first_call,
        MAX(called_at) AS last_call
    FROM tool_search_calls
    WHERE {condition}
    GROUP BY session_id
),
loads AS (
    SELECT
        l.session_id,
        {TOOL_SEARCH_LOAD_TOTALS_SQL},
        COUNT(*) FILTER (WHERE l.token_source = 'unsized') AS unsized_loads,
        string_agg(DISTINCT l.server, ', ' ORDER BY l.server) AS servers
    FROM tool_search_loads l
    WHERE {condition}
    GROUP BY l.session_id
)
SELECT
    c.session_id,
    ls.project,
    c.first_call,
    c.last_call,
    c.calls,
    c.searches,
    COALESCE(l.loads, 0) AS loads,
    l.tokens,
    l.reread_tokens,
    COALESCE(l.unsized_loads, 0) AS unsized_loads,
    COALESCE(l.unused_loads, 0) AS unused_loads,
    l.servers
FROM calls c
LEFT JOIN loads l ON l.session_id = c.session_id
LEFT JOIN logical_sessions ls ON ls.session_id = c.session_id
"""  # noqa: S608


def tool_search_server_rollup_sql(condition: str = "TRUE") -> str:
    """One row per MCP server (or ``built-in``) whose tools were loaded."""
    return f"""
SELECT
    l.server,
    COUNT(DISTINCT l.tool_name) AS tools,
    COUNT(DISTINCT l.session_id) AS sessions,
    {TOOL_SEARCH_LOAD_TOTALS_SQL}
FROM tool_search_loads l
WHERE {condition}
GROUP BY l.server
"""  # noqa: S608


def tool_search_tool_rollup_sql(condition: str = "TRUE") -> str:
    """One row per loaded tool, with its measured size."""
    return f"""
SELECT
    l.tool_name,
    l.server,
    ANY_VALUE(s.tokens) AS size,
    ANY_VALUE(s.method) AS size_method,
    ANY_VALUE(s.samples) AS size_samples,
    ANY_VALUE(s.min_tokens) AS size_min,
    ANY_VALUE(s.max_tokens) AS size_max,
    COUNT(DISTINCT l.session_id) AS sessions,
    COUNT(*) FILTER (WHERE l.mode = 'search') AS via_search,
    {TOOL_SEARCH_LOAD_TOTALS_SQL}
FROM tool_search_loads l
LEFT JOIN tool_schema_tokens s ON s.tool_name = l.tool_name
WHERE {condition}
GROUP BY l.tool_name, l.server
"""  # noqa: S608


# --------------------------------------------------------------------------
# MCP output rollups over ``tool_calls`` (``result_chars`` / ``result_images``).
#
# How much text each MCP tool call returned to the model. ``condition`` is a
# trusted SQL predicate over ``tool_calls`` columns aliased ``t``; bind its
# values as ``$named`` parameters. Calls without a result (interrupted, or
# still running when the log ended) count as calls but not in the size stats.
# None of the rollups orders or limits.
# --------------------------------------------------------------------------

MCP_SERVER_SQL = "split_part(t.tool_name, '__', 2)"

MCP_OUTPUT_STATS_SQL = (
    "COUNT(*) AS calls, "
    "COUNT(*) FILTER (WHERE t.is_error = 'true') AS errors, "
    "SUM(t.result_chars) AS total_chars, "
    "MIN(t.result_chars) AS min_chars, "
    "MAX(t.result_chars) AS max_chars, "
    "ROUND(AVG(t.result_chars))::BIGINT AS mean_chars, "
    "ROUND(MEDIAN(t.result_chars))::BIGINT AS median_chars, "
    "SUM(t.result_images) AS images"
)


def mcp_calls_where(condition: str = "TRUE") -> str:
    """``WHERE`` predicate: MCP calls in ``tool_calls t`` matching ``condition``."""
    return f"starts_with(t.tool_name, 'mcp__') AND ({condition})"


def mcp_output_totals_sql(condition: str = "TRUE") -> str:
    """One row: the size statistics over every matching MCP call."""
    return f"""
SELECT
    COUNT(DISTINCT t.session_id) AS sessions,
    {MCP_OUTPUT_STATS_SQL}
FROM tool_calls t
WHERE {mcp_calls_where(condition)}
"""  # noqa: S608


def mcp_output_session_rollup_sql(condition: str = "TRUE") -> str:
    """One row per session with MCP tool calls."""
    return f"""
SELECT
    t.session_id,
    ANY_VALUE(ls.project) AS project,
    MIN(t.called_at) AS first_call,
    MAX(t.called_at) AS last_call,
    COUNT(DISTINCT {MCP_SERVER_SQL}) AS servers,
    {MCP_OUTPUT_STATS_SQL}
FROM tool_calls t
LEFT JOIN logical_sessions ls ON ls.session_id = t.session_id
WHERE {mcp_calls_where(condition)}
GROUP BY t.session_id
"""  # noqa: S608


def mcp_output_server_rollup_sql(condition: str = "TRUE") -> str:
    """One row per MCP server."""
    return f"""
SELECT
    {MCP_SERVER_SQL} AS server,
    COUNT(DISTINCT t.tool_name) AS tools,
    COUNT(DISTINCT t.session_id) AS sessions,
    {MCP_OUTPUT_STATS_SQL}
FROM tool_calls t
WHERE {mcp_calls_where(condition)}
GROUP BY ALL
"""  # noqa: S608


def mcp_output_tool_rollup_sql(condition: str = "TRUE") -> str:
    """One row per MCP tool."""
    return f"""
SELECT
    t.tool_name,
    {MCP_SERVER_SQL} AS server,
    COUNT(DISTINCT t.session_id) AS sessions,
    {MCP_OUTPUT_STATS_SQL}
FROM tool_calls t
WHERE {mcp_calls_where(condition)}
GROUP BY ALL
"""  # noqa: S608
