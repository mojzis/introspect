"""ToolSearch accounting: what deferred-tool loading put into context.

Claude Code defers most MCP tools (and a few built-ins): the model sees only
their names until it calls ``ToolSearch``, whose result is a list of
``tool_reference`` blocks. The API expands each reference into the full tool
definition, so the schema text never reaches the transcript. The only record
of its size is the context growth the next request reports.

Measurement rule (one home, like ``cache_ttl.py``)::

    context      = input_tokens + cache_read_tokens + cache_creation_effective
    growth       = context(next request) - context(request) - output_tokens(request)
    measured     = growth, when ToolSearch was the request's only tool call

Requests are ordered per log *file* (``raw_messages.file_path``), not per
``(session_id, is_sidechain)`` as ``cache_requests`` does: parallel subagents
share a session id but each has its own context, so a session-wide chain
interleaves them and the deltas are noise.

``output_tokens`` covers the assistant turn that made the call (text,
thinking, the ``tool_use`` block); what remains is the ``tool_result`` with
the expanded definitions plus a few dozen tokens of wrapper. When the same
request made other tool calls in parallel, their results land in the same
growth, so the call is not measured; its tokens are estimated from tool sizes.

Tool sizes (``tool_schema_tokens``) come from measured calls only:

* ``alone`` — median growth of measured calls that loaded just this tool;
* ``derived`` — a measured call where this was the only tool without an
  ``alone`` size: growth minus the known sizes of the others;
* ``shared`` — the same residual split evenly between several unknown tools.

Per-load tokens (``tool_search_loads.token_source``):

* ``measured`` — the call's measured growth, split across its tools in
  proportion to their sizes (exact for a single-tool load);
* ``estimated`` — the call was not measured; the tool's size, scaled down
  when the sizes of the call's tools add up to more than the context grew
  (a schema can shrink between the measurement and this load);
* ``unsized`` — neither: ``tokens`` is NULL. The growth after such a call
  also holds its parallel calls' results, so it is not used as a stand-in.
"""

from __future__ import annotations

from introspect.cache_ttl import CACHE_CREATION_EFFECTIVE_SQL

TOOL_SEARCH_TOOL_NAME = "ToolSearch"

# Label for deferred tools that are not MCP tools (Monitor, CronCreate, ...).
BUILT_IN_SERVER = "built-in"


def server_sql(column: str) -> str:
    """``mcp__<server>__<tool>`` → server; anything else is a deferred built-in."""
    return (
        f"CASE WHEN starts_with({column}, 'mcp__') "
        f"THEN split_part({column}, '__', 2) "
        f"ELSE '{BUILT_IN_SERVER}' END"
    )


# One row per ToolSearch call, with the context growth that followed it.
TOOL_SEARCH_CALLS_BODY = f"""
WITH calls AS (
    SELECT
        t.session_id,
        t.tool_use_id,
        t.called_at,
        json_extract_string(t.tool_input, '$.query') AS query,
        COALESCE(
            TRY_CAST(json_extract(t.tool_use_result, '$.matches') AS VARCHAR[]),
            []::VARCHAR[]
        ) AS matches,
        TRY_CAST(
            json_extract_string(t.tool_use_result, '$.total_deferred_tools')
            AS INTEGER
        ) AS total_deferred_tools,
        r.file_path,
        COALESCE(r.is_sidechain, FALSE) AS is_sidechain,
        json_extract_string(r.message, '$.id') AS message_id
    FROM tool_calls t
    JOIN session_messages_enriched e
      ON e.session_id = t.session_id
     AND e.tool_use_id = t.tool_use_id
     AND e.kind = 'agent_tool_call'
    JOIN raw_messages r
      ON r.session_id = e.session_id
     AND r.uuid = e.uuid
    WHERE t.tool_name = '{TOOL_SEARCH_TOOL_NAME}'
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY t.tool_use_id ORDER BY r.timestamp
    ) = 1
),
siblings AS (
    -- Tool calls made in the same API response as each ToolSearch call.
    SELECT
        r.file_path,
        json_extract_string(r.message, '$.id') AS message_id,
        COUNT(DISTINCT e.tool_use_id) AS parallel_tool_calls
    FROM session_messages_enriched e
    JOIN raw_messages r
      ON r.session_id = e.session_id
     AND r.uuid = e.uuid
    WHERE e.kind = 'agent_tool_call'
      AND e.session_id IN (SELECT session_id FROM calls)
    GROUP BY ALL
),
requests AS (
    SELECT
        r.file_path,
        a.message_id,
        a.timestamp,
        a.output_tokens,
        a.input_tokens + a.cache_read_tokens + {CACHE_CREATION_EFFECTIVE_SQL}
            AS context
    FROM assistant_message_costs a
    JOIN raw_messages r
      ON r.session_id = a.session_id
     AND r.uuid = a.uuid
    WHERE a.model IS DISTINCT FROM '<synthetic>'
      AND r.file_path IN (SELECT file_path FROM calls)
),
sequenced AS (
    SELECT
        *,
        LEAD(context) OVER w AS next_context,
        COUNT(*) OVER (
            PARTITION BY file_path ORDER BY timestamp, message_id
            ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
        ) AS requests_after
    FROM requests
    WINDOW w AS (PARTITION BY file_path ORDER BY timestamp, message_id)
)
SELECT
    c.session_id,
    c.tool_use_id,
    c.called_at,
    c.is_sidechain,
    c.file_path,
    c.query,
    CASE WHEN starts_with(c.query, 'select:') THEN 'select' ELSE 'search' END
        AS mode,
    c.matches,
    len(c.matches) AS match_count,
    c.total_deferred_tools,
    COALESCE(sib.parallel_tool_calls, 1) AS parallel_tool_calls,
    s.context AS context_before,
    s.next_context - s.context - s.output_tokens AS context_growth,
    CASE
        WHEN COALESCE(sib.parallel_tool_calls, 1) = 1
         AND s.next_context - s.context - s.output_tokens >= 0
        THEN s.next_context - s.context - s.output_tokens
    END AS measured_tokens,
    COALESCE(s.requests_after, 0) AS requests_after
FROM calls c
LEFT JOIN sequenced s
       ON s.file_path = c.file_path
      AND s.message_id = c.message_id
LEFT JOIN siblings sib
       ON sib.file_path = c.file_path
      AND sib.message_id = c.message_id
"""  # noqa: S608

# One row per tool that measured calls let us size.
TOOL_SCHEMA_TOKENS_BODY = f"""
WITH clean AS (
    SELECT tool_use_id, measured_tokens, matches, match_count
    FROM tool_search_calls
    WHERE measured_tokens IS NOT NULL AND match_count > 0
),
alone AS (
    SELECT
        matches[1] AS tool_name,
        MEDIAN(measured_tokens) AS tokens,
        COUNT(*) AS samples,
        MIN(measured_tokens) AS min_tokens,
        MAX(measured_tokens) AS max_tokens,
        'alone' AS method
    FROM clean
    WHERE match_count = 1
    GROUP BY 1
),
exploded AS (
    SELECT c.tool_use_id, c.measured_tokens, unnest(c.matches) AS tool_name
    FROM clean c
    WHERE c.match_count > 1
),
known AS (
    SELECT e.*, a.tokens AS known_tokens
    FROM exploded e
    LEFT JOIN alone a USING (tool_name)
),
residuals AS (
    SELECT
        tool_use_id,
        ANY_VALUE(measured_tokens) - COALESCE(SUM(known_tokens), 0) AS residual,
        COUNT(*) FILTER (WHERE known_tokens IS NULL) AS n_unknown
    FROM known
    GROUP BY 1
),
shares AS (
    SELECT k.tool_name, r.residual / r.n_unknown AS share, r.n_unknown
    FROM known k
    JOIN residuals r USING (tool_use_id)
    WHERE k.known_tokens IS NULL AND r.residual > 0
    -- Keep each tool's least-shared samples: one unknown beats an even split.
    QUALIFY r.n_unknown = MIN(r.n_unknown) OVER (PARTITION BY k.tool_name)
),
derived AS (
    SELECT
        tool_name,
        MEDIAN(share) AS tokens,
        COUNT(*) AS samples,
        MIN(share) AS min_tokens,
        MAX(share) AS max_tokens,
        CASE WHEN MIN(n_unknown) = 1 THEN 'derived' ELSE 'shared' END AS method
    FROM shares
    GROUP BY 1
),
sized AS (
    SELECT * FROM alone
    UNION ALL BY NAME
    SELECT * FROM derived
)
SELECT
    tool_name,
    {server_sql("tool_name")} AS server,
    ROUND(tokens)::BIGINT AS tokens,
    method,
    samples,
    ROUND(min_tokens)::BIGINT AS min_tokens,
    ROUND(max_tokens)::BIGINT AS max_tokens
FROM sized
"""  # noqa: S608

# One row per tool a ToolSearch call loaded, with its attributed tokens.
TOOL_SEARCH_LOADS_BODY = f"""
WITH loads AS (
    SELECT
        c.session_id,
        c.tool_use_id,
        c.called_at,
        c.is_sidechain,
        c.file_path,
        c.mode,
        c.match_count,
        c.measured_tokens,
        c.context_growth,
        c.requests_after,
        unnest(c.matches) AS tool_name
    FROM tool_search_calls c
    WHERE c.match_count > 0
),
sized AS (
    SELECT l.*, s.tokens AS size
    FROM loads l
    LEFT JOIN tool_schema_tokens s USING (tool_name)
),
per_call AS (
    SELECT
        tool_use_id,
        COALESCE(SUM(size), 0) AS known_size,
        COUNT(*) FILTER (WHERE size IS NULL) AS n_unknown
    FROM sized
    GROUP BY 1
),
attributed AS (
    SELECT
        s.*,
        CASE
            WHEN s.measured_tokens IS NOT NULL THEN
                CASE
                    WHEN p.n_unknown = 0 AND p.known_size > 0
                    THEN s.measured_tokens * s.size / p.known_size
                    ELSE s.measured_tokens / s.match_count
                END
            -- Growth also holds the parallel calls' results, so it caps
            -- the estimate: sizes measured against an older, larger schema
            -- must not add more than the context actually grew.
            WHEN s.context_growth >= 0 AND p.known_size > s.context_growth
            THEN s.size * s.context_growth / p.known_size
            ELSE s.size
        END AS tokens_raw,
        CASE
            WHEN s.measured_tokens IS NOT NULL THEN 'measured'
            WHEN s.size IS NOT NULL THEN 'estimated'
            ELSE 'unsized'
        END AS token_source
    FROM sized s
    JOIN per_call p USING (tool_use_id)
),
later_calls AS (
    -- Calls to loaded tools, placed in their log file (= context).
    SELECT r.file_path, t.tool_name, t.tool_use_id, t.called_at
    FROM tool_calls t
    JOIN session_messages_enriched e
      ON e.session_id = t.session_id
     AND e.tool_use_id = t.tool_use_id
     AND e.kind = 'agent_tool_call'
    JOIN raw_messages r
      ON r.session_id = e.session_id
     AND r.uuid = e.uuid
    WHERE t.session_id IN (SELECT session_id FROM loads)
      AND t.tool_name IN (SELECT tool_name FROM loads)
),
used AS (
    -- How often the context that loaded the tool then called it.
    SELECT
        a.tool_use_id,
        a.tool_name,
        COUNT(DISTINCT u.tool_use_id) AS used_after
    FROM attributed a
    LEFT JOIN later_calls u
           ON u.file_path = a.file_path
          AND u.tool_name = a.tool_name
          AND u.called_at > a.called_at
    GROUP BY ALL
)
SELECT
    a.session_id,
    a.tool_use_id,
    a.called_at,
    a.is_sidechain,
    a.mode,
    a.tool_name,
    {server_sql("a.tool_name")} AS server,
    ROUND(a.tokens_raw)::BIGINT AS tokens,
    a.token_source,
    a.requests_after,
    ROUND(a.tokens_raw)::BIGINT * a.requests_after AS reread_tokens,
    u.used_after
FROM attributed a
JOIN used u USING (tool_use_id, tool_name)
"""  # noqa: S608
