"""``tool_calls.result_chars`` / ``result_images`` and the MCP output rollups.

Expected numbers come from the table above ``write_mcp_output_session``.
"""

import tempfile
from pathlib import Path

import duckdb
import pytest

from introspect.db import materialize_views
from introspect.sql_fragments import (
    mcp_output_server_rollup_sql,
    mcp_output_session_rollup_sql,
    mcp_output_tool_rollup_sql,
)

from .conftest import MO_SID, glob_pattern, write_mcp_output_session


@pytest.fixture(scope="module")
def mo_conn():
    with tempfile.TemporaryDirectory() as tmp:
        write_mcp_output_session(Path(tmp))
        conn = duckdb.connect(":memory:")
        materialize_views(conn, glob_pattern(Path(tmp)), 0, resolve_projects=False)
        yield conn
        conn.close()


_SERVER_KEYS = (
    "calls",
    "errors",
    "tools",
    "total_chars",
    "min_chars",
    "median_chars",
    "mean_chars",
    "max_chars",
)


def _row(conn, sql: str, key: str, value: str) -> dict:
    cursor = conn.execute(f"SELECT * FROM ({sql}) WHERE {key} = ?", [value])
    names = [d[0] for d in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True))


def test_result_sizes_per_call(mo_conn):
    rows = {
        tool_use_id: (chars, images)
        for tool_use_id, chars, images in mo_conn.execute(
            "SELECT tool_use_id, result_chars, result_images FROM tool_calls"
        ).fetchall()
    }
    assert rows == {
        "o1": (100, 0),
        "o2": (500, 0),
        "o3": (50, 1),
        "o4": (4, 0),
        "o5": (1000, 0),
        "o6": (None, 0),
        "o7": (70, 0),
        "p1": (600, 0),
        "p2": (40, 0),
    }


def test_server_rollup_stats(mo_conn):
    linear = _row(mo_conn, mcp_output_server_rollup_sql(), "server", "linear")
    stats = {k: linear[k] for k in _SERVER_KEYS}
    assert stats == {
        "calls": 5,
        "errors": 1,
        "tools": 4,
        "total_chars": 674,
        "min_chars": 4,
        "median_chars": 85,
        "mean_chars": 169,
        "max_chars": 500,
    }


def test_session_rollup_skips_non_mcp_tools(mo_conn):
    session = _row(mo_conn, mcp_output_session_rollup_sql(), "session_id", MO_SID)
    assert (session["calls"], session["total_chars"], session["images"]) == (6, 724, 1)
    assert session["servers"] == 2


def test_tool_rollup_counts_unanswered_call(mo_conn):
    save = _row(
        mo_conn, mcp_output_tool_rollup_sql(), "tool_name", "mcp__linear__save_issue"
    )
    assert (save["calls"], save["total_chars"], save["max_chars"]) == (1, None, None)
