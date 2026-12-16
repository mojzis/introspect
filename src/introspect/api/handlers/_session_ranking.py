"""Shared shape of the ranked-sessions pages (Tool Search, MCP Output).

Both list sessions from a per-session rollup, sorted by an allowlisted key and
paged, next to one selected session's detail pane. The rollup SQL and the pane
contents are each page's own; the listing, paging and selection live here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import duckdb

from ._helpers import clean_title, fetch_dicts

SESSIONS_PER_PAGE = 50


def titled_sessions(
    db: duckdb.DuckDBPyConnection,
    rollup_sql: str,
    tail: str = "",
    params: dict | None = None,
) -> list[dict]:
    """Rows of a per-session rollup, each with a display ``title``."""
    rows = fetch_dicts(
        db,
        f"SELECT r.*, st.first_prompt FROM ({rollup_sql}) r "  # noqa: S608
        f"LEFT JOIN session_titles st ON st.session_id = r.session_id {tail}",
        params,
    )
    for row in rows:
        row["title"] = clean_title(row.pop("first_prompt") or "")[:120]
    return rows


@dataclass(frozen=True)
class RankedSessionsPage:
    """What one ranked-sessions page fixes; the request supplies the rest.

    ``sort_cols`` maps sort keys to ``ORDER BY`` terms over ``rollup_sql``;
    the first key is the default. ``detail`` builds the selected session's
    pane, or returns None when the session has nothing to show.
    """

    rollup_sql: str
    count_sql: str
    sort_cols: dict[str, str]
    detail: Callable[[duckdb.DuckDBPyConnection, str], dict | None]


def ranked_sessions_context(
    db: duckdb.DuckDBPyConnection,
    spec: RankedSessionsPage,
    *,
    sort: str,
    page: int,
    session: str,
) -> dict:
    """Template context for one page of ranked sessions plus a detail pane.

    An unknown ``sort`` falls back to the default; with no ``session`` the
    top row is selected.
    """
    sort_cols = spec.sort_cols
    sort_key = sort if sort in sort_cols else next(iter(sort_cols))
    row = db.execute(spec.count_sql).fetchone()
    total = row[0] if row else 0
    total_pages = max(1, math.ceil(total / SESSIONS_PER_PAGE))
    page_num = min(page, total_pages)
    sessions = titled_sessions(
        db,
        spec.rollup_sql,
        f"ORDER BY {sort_cols[sort_key]}, r.session_id LIMIT $limit OFFSET $offset",
        {"limit": SESSIONS_PER_PAGE, "offset": (page_num - 1) * SESSIONS_PER_PAGE},
    )
    selected = session.strip() or (sessions[0]["session_id"] if sessions else "")
    pane = spec.detail(db, selected) if selected else None
    return {
        "sessions": sessions,
        "selected": selected if pane else "",
        "detail": pane,
        "sort": sort_key,
        "sort_options": list(sort_cols),
        "page": page_num,
        "total_pages": total_pages,
        "total_sessions": total,
    }
