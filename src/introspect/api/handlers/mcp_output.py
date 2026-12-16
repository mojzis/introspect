"""MCP output pages: how much text MCP tool calls returned to the model.

Reads ``tool_calls.result_chars`` / ``result_images`` through the shared
rollups in ``introspect.sql_fragments``; no size math happens here.
"""

from __future__ import annotations

import duckdb
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from introspect.sql_fragments import (
    MCP_SERVER_SQL,
    mcp_calls_where,
    mcp_output_server_rollup_sql,
    mcp_output_session_rollup_sql,
    mcp_output_tool_rollup_sql,
    mcp_output_totals_sql,
)

from ._helpers import conn, fetch_dicts, parent, templates
from ._session_ranking import (
    RankedSessionsPage,
    ranked_sessions_context,
    titled_sessions,
)

CALLS_PER_SESSION = 200
LARGEST_CALLS = 50

_BY_CHARS = "ORDER BY total_chars DESC NULLS LAST"
_ONE_SESSION = "t.session_id = $session_id"
_ONE_SERVER = f"$server IS NULL OR {MCP_SERVER_SQL} = $server"

# One row per MCP call, for the per-session and largest-calls lists.
_CALL_COLUMNS = f"""
    t.session_id,
    t.tool_use_id,
    t.called_at,
    t.tool_name,
    {MCP_SERVER_SQL} AS server,
    LEFT(t.tool_input, 160) AS input_preview,
    t.is_error = 'true' AS is_error,
    t.result_chars,
    t.result_images
"""


def _mcp_calls(
    db: duckdb.DuckDBPyConnection,
    condition: str,
    order_by: str,
    params: dict,
    limit: int,
) -> list[dict]:
    """Individual MCP calls matching ``condition``."""
    return fetch_dicts(
        db,
        f"SELECT {_CALL_COLUMNS} FROM tool_calls t "  # noqa: S608
        f"WHERE {mcp_calls_where(condition)} ORDER BY {order_by} LIMIT $limit",
        {**params, "limit": limit},
    )


def _session_detail(db: duckdb.DuckDBPyConnection, session_id: str) -> dict | None:
    """Everything the right-hand pane shows for one session."""
    params = {"session_id": session_id}
    heads = titled_sessions(db, mcp_output_session_rollup_sql(_ONE_SESSION), "", params)
    if not heads:
        return None
    servers = fetch_dicts(
        db, f"{mcp_output_server_rollup_sql(_ONE_SESSION)} {_BY_CHARS}, server", params
    )
    tools = fetch_dicts(
        db, f"{mcp_output_tool_rollup_sql(_ONE_SESSION)} {_BY_CHARS}, tool_name", params
    )
    calls = _mcp_calls(db, _ONE_SESSION, "t.called_at", params, CALLS_PER_SESSION)
    return {
        "head": heads[0],
        "servers": servers,
        "tools": tools,
        "calls": calls,
        "calls_truncated": heads[0]["calls"] > len(calls),
    }


_PAGE = RankedSessionsPage(
    rollup_sql=mcp_output_session_rollup_sql(),
    count_sql=f"SELECT COUNT(DISTINCT t.session_id) FROM tool_calls t "  # noqa: S608
    f"WHERE {mcp_calls_where()}",
    # Sort key → ORDER BY over the session rollup; the first is the default.
    sort_cols={
        "chars": "total_chars DESC NULLS LAST",
        "max": "max_chars DESC NULLS LAST",
        "calls": "calls DESC",
        "recent": "last_call DESC",
    },
    detail=_session_detail,
)


async def mcp_output(
    request: Request, session: str, sort: str, page: int
) -> HTMLResponse:
    """Sessions ranked by MCP output, with one session's breakdown."""
    context = ranked_sessions_context(
        conn(request), _PAGE, sort=sort, page=page, session=session
    )
    return templates.TemplateResponse(
        request, "mcp_output.html", {"parent": parent(request), **context}
    )


async def mcp_output_session(request: Request, session_id: str) -> HTMLResponse:
    """The right-hand pane alone, swapped in when a session is picked."""
    detail = _session_detail(conn(request), session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="No MCP calls in that session.")
    return templates.TemplateResponse(
        request, "_mcp_output_session.html", {"detail": detail}
    )


async def mcp_output_tools(request: Request, server: str) -> HTMLResponse:
    """Overview per MCP server and per tool, across all sessions."""
    db = conn(request)
    server_name = server.strip()
    params = {"server": server_name or None}

    totals = fetch_dicts(db, mcp_output_totals_sql())[0]
    servers = fetch_dicts(db, f"{mcp_output_server_rollup_sql()} {_BY_CHARS}, server")
    tools = fetch_dicts(
        db, f"{mcp_output_tool_rollup_sql(_ONE_SERVER)} {_BY_CHARS}, tool_name", params
    )
    largest = _mcp_calls(
        db, _ONE_SERVER, "t.result_chars DESC NULLS LAST", params, LARGEST_CALLS
    )
    return templates.TemplateResponse(
        request,
        "mcp_output_tools.html",
        {
            "parent": parent(request),
            "totals": totals,
            "servers": servers,
            "tools": tools,
            "largest": largest,
            "filter_server": server_name,
        },
    )
