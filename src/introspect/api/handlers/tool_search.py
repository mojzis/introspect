"""ToolSearch pages: what deferred-tool loading put into context.

Reads ``tool_search_calls`` / ``tool_search_loads`` / ``tool_schema_tokens``
(built in ``introspect.tool_search``) through the shared rollups in
``introspect.sql_fragments``, which the MCP templates use too; no token math
happens here.
"""

from __future__ import annotations

import duckdb
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from introspect.sql_fragments import (
    tool_search_server_rollup_sql,
    tool_search_session_rollup_sql,
    tool_search_tool_rollup_sql,
)

from ._helpers import conn, fetch_dicts, parent, templates
from ._session_ranking import (
    RankedSessionsPage,
    ranked_sessions_context,
    titled_sessions,
)

_BY_TOKENS = "ORDER BY tokens DESC NULLS LAST"
_ONE_SESSION = "session_id = $session_id"


def _session_detail(db: duckdb.DuckDBPyConnection, session_id: str) -> dict | None:
    """Everything the right-hand pane shows for one session."""
    params = {"session_id": session_id}
    heads = titled_sessions(
        db, tool_search_session_rollup_sql(_ONE_SESSION), "", params
    )
    if not heads:
        return None
    servers = fetch_dicts(
        db,
        f"{tool_search_server_rollup_sql(_ONE_SESSION)} {_BY_TOKENS}, server",
        params,
    )
    tools = fetch_dicts(
        db,
        f"{tool_search_tool_rollup_sql('l.' + _ONE_SESSION)} {_BY_TOKENS}, tool_name",
        params,
    )
    calls = fetch_dicts(
        db,
        """
        SELECT
            c.tool_use_id,
            c.called_at,
            c.is_sidechain,
            c.mode,
            c.query,
            c.matches,
            c.parallel_tool_calls,
            c.measured_tokens,
            SUM(l.tokens) AS tokens,
            COUNT(*) FILTER (WHERE l.token_source = 'unsized') AS unsized
        FROM tool_search_calls c
        LEFT JOIN tool_search_loads l ON l.tool_use_id = c.tool_use_id
        WHERE c.session_id = $session_id
        GROUP BY ALL
        ORDER BY c.called_at
        """,
        params,
    )
    return {"head": heads[0], "servers": servers, "tools": tools, "calls": calls}


_PAGE = RankedSessionsPage(
    rollup_sql=tool_search_session_rollup_sql(),
    count_sql="SELECT COUNT(DISTINCT session_id) FROM tool_search_calls",
    # Sort key → ORDER BY over the session rollup; the first is the default.
    sort_cols={
        "tokens": "tokens DESC NULLS LAST",
        "reread": "reread_tokens DESC NULLS LAST",
        "calls": "calls DESC",
        "recent": "last_call DESC",
    },
    detail=_session_detail,
)


async def tool_search(
    request: Request, session: str, sort: str, page: int
) -> HTMLResponse:
    """Sessions ranked by ToolSearch tokens, with one session's breakdown."""
    context = ranked_sessions_context(
        conn(request), _PAGE, sort=sort, page=page, session=session
    )
    return templates.TemplateResponse(
        request, "tool_search.html", {"parent": parent(request), **context}
    )


async def tool_search_session(request: Request, session_id: str) -> HTMLResponse:
    """The right-hand pane alone, swapped in when a session is picked."""
    detail = _session_detail(conn(request), session_id)
    if detail is None:
        raise HTTPException(
            status_code=404, detail="No ToolSearch calls in that session."
        )
    return templates.TemplateResponse(
        request, "_tool_search_session.html", {"detail": detail}
    )


async def tool_search_tools(request: Request, server: str) -> HTMLResponse:
    """Overview per MCP server and per tool, across all sessions."""
    db = conn(request)
    server_name = server.strip()

    totals = fetch_dicts(
        db,
        """
        SELECT
            COUNT(*) AS calls,
            COUNT(*) FILTER (WHERE mode = 'search') AS searches,
            COUNT(*) FILTER (WHERE match_count = 0) AS misses,
            COUNT(DISTINCT session_id) AS sessions,
            (SELECT COUNT(*) FROM tool_search_loads) AS loads,
            (SELECT SUM(tokens) FROM tool_search_loads) AS tokens,
            (SELECT SUM(reread_tokens) FROM tool_search_loads) AS reread_tokens,
            (SELECT COUNT(*) FROM tool_search_loads WHERE used_after = 0)
                AS unused_loads
        FROM tool_search_calls
        """,
    )[0]
    servers = fetch_dicts(db, f"{tool_search_server_rollup_sql()} {_BY_TOKENS}, server")
    tools = fetch_dicts(
        db,
        f"{tool_search_tool_rollup_sql('$server IS NULL OR l.server = $server')} "
        f"{_BY_TOKENS}, tool_name",
        {"server": server_name or None},
    )
    searches = fetch_dicts(
        db,
        """
        SELECT session_id, called_at, mode, query, matches, measured_tokens
        FROM tool_search_calls
        WHERE mode = 'search' OR match_count = 0
        ORDER BY called_at DESC
        LIMIT 100
        """,
    )
    return templates.TemplateResponse(
        request,
        "tool_search_tools.html",
        {
            "parent": parent(request),
            "totals": totals,
            "servers": servers,
            "tools": tools,
            "searches": searches,
            "filter_server": server_name,
        },
    )
