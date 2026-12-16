"""ToolSearch pages: what deferred-tool loading put into context.

Reads ``tool_search_calls`` / ``tool_search_loads`` / ``tool_schema_tokens``
(built in ``introspect.tool_search``) through the shared rollups in
``introspect.sql_fragments``, which the MCP templates use too; no token math
happens here.
"""

from __future__ import annotations

import math

import duckdb
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from introspect.sql_fragments import (
    tool_search_server_rollup_sql,
    tool_search_session_rollup_sql,
    tool_search_tool_rollup_sql,
)

from ._helpers import clean_title, conn, parent, templates

SESSIONS_PER_PAGE = 50

# Sort key → ORDER BY over the session rollup.
SESSION_SORT_COLS = {
    "tokens": "tokens DESC NULLS LAST",
    "reread": "reread_tokens DESC NULLS LAST",
    "calls": "calls DESC",
    "recent": "last_call DESC",
}
SESSION_SORT_DEFAULT = "tokens"

_BY_TOKENS = "ORDER BY tokens DESC NULLS LAST"
_ONE_SESSION = "session_id = $session_id"


def _rows(
    db: duckdb.DuckDBPyConnection, sql: str, params: dict | None = None
) -> list[dict]:
    """Run ``sql`` and return its rows as column-keyed dicts."""
    cursor = db.execute(sql, params or {})
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def _sessions(
    db: duckdb.DuckDBPyConnection, condition: str, tail: str, params: dict
) -> list[dict]:
    """Session rollup rows with a display title."""
    rows = _rows(
        db,
        f"SELECT r.*, st.first_prompt "  # noqa: S608
        f"FROM ({tool_search_session_rollup_sql(condition)}) r "
        f"LEFT JOIN session_titles st ON st.session_id = r.session_id {tail}",
        params,
    )
    for row in rows:
        row["title"] = clean_title(row.pop("first_prompt") or "")[:120]
    return rows


def _session_detail(db: duckdb.DuckDBPyConnection, session_id: str) -> dict | None:
    """Everything the right-hand pane shows for one session."""
    params = {"session_id": session_id}
    heads = _sessions(db, _ONE_SESSION, "", params)
    if not heads:
        return None
    servers = _rows(
        db,
        f"{tool_search_server_rollup_sql(_ONE_SESSION)} {_BY_TOKENS}, server",
        params,
    )
    tools = _rows(
        db,
        f"{tool_search_tool_rollup_sql('l.' + _ONE_SESSION)} {_BY_TOKENS}, tool_name",
        params,
    )
    calls = _rows(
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


async def tool_search(
    request: Request, session: str, sort: str, page: int
) -> HTMLResponse:
    """Sessions ranked by ToolSearch tokens, with one session's breakdown."""
    db = conn(request)
    sort_key = sort if sort in SESSION_SORT_COLS else SESSION_SORT_DEFAULT

    total = db.execute(
        "SELECT COUNT(DISTINCT session_id) FROM tool_search_calls"
    ).fetchone()[0]
    total_pages = max(1, math.ceil(total / SESSIONS_PER_PAGE))
    page_num = min(page, total_pages)
    sessions = _sessions(
        db,
        "TRUE",
        f"ORDER BY {SESSION_SORT_COLS[sort_key]}, r.session_id "
        "LIMIT $limit OFFSET $offset",
        {"limit": SESSIONS_PER_PAGE, "offset": (page_num - 1) * SESSIONS_PER_PAGE},
    )

    selected = session.strip() or (sessions[0]["session_id"] if sessions else "")
    detail = _session_detail(db, selected) if selected else None

    return templates.TemplateResponse(
        request,
        "tool_search.html",
        {
            "parent": parent(request),
            "sessions": sessions,
            "selected": selected if detail else "",
            "detail": detail,
            "sort": sort_key,
            "sort_options": list(SESSION_SORT_COLS),
            "page": page_num,
            "total_pages": total_pages,
            "total_sessions": total,
        },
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

    totals = _rows(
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
    servers = _rows(db, f"{tool_search_server_rollup_sql()} {_BY_TOKENS}, server")
    tools = _rows(
        db,
        f"{tool_search_tool_rollup_sql('$server IS NULL OR l.server = $server')} "
        f"{_BY_TOKENS}, tool_name",
        {"server": server_name or None},
    )
    searches = _rows(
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
