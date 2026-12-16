"""ToolSearch accounting relations over the hand-checkable fixture.

``write_tool_search_session`` documents every context size; the expected
numbers below are worked out from that table, not snapshotted.
"""

import tempfile
from pathlib import Path

import duckdb
import pytest

from introspect.db import materialize_views

from .conftest import (
    TS_COMMENTS,
    TS_GET,
    TS_SAVE,
    glob_pattern,
    make_user_message,
    ts_assistant,
    ts_at,
    ts_call,
    ts_result,
    write_jsonl,
    write_tool_search_session,
)


@pytest.fixture(scope="module")
def ts_conn():
    with tempfile.TemporaryDirectory() as tmp:
        write_tool_search_session(Path(tmp))
        conn = duckdb.connect(":memory:")
        materialize_views(conn, glob_pattern(Path(tmp)), 0, resolve_projects=False)
        yield conn
        conn.close()


def _calls(conn) -> dict[str, dict]:
    cur = conn.execute(
        "SELECT tool_use_id, mode, match_count, parallel_tool_calls, "
        "context_growth, measured_tokens, requests_after FROM tool_search_calls"
    )
    names = [d[0] for d in cur.description]
    return {row[0]: dict(zip(names, row, strict=True)) for row in cur.fetchall()}


def _loads(conn) -> dict[tuple[str, str], tuple]:
    rows = conn.execute(
        "SELECT tool_use_id, tool_name, tokens, token_source, reread_tokens "
        "FROM tool_search_loads"
    ).fetchall()
    return {(r[0], r[1]): r[2:] for r in rows}


def test_single_call_measures_context_growth_minus_output(ts_conn):
    """10_820 - 10_000 - 20 output tokens = 800 for get_issue alone."""
    ts1 = _calls(ts_conn)["ts1"]
    assert (ts1["measured_tokens"], ts1["requests_after"]) == (800, 5)


def test_parallel_call_is_not_measured(ts_conn):
    """ts3 shared its request with a Bash call, so its growth is not its own."""
    ts3 = _calls(ts_conn)["ts3"]
    assert ts3["parallel_tool_calls"] == 2
    assert ts3["context_growth"] == 1000
    assert ts3["measured_tokens"] is None


def test_subagent_is_measured_against_its_own_file(ts_conn):
    """Agent B's 50k-context requests run between agent A's two requests."""
    assert _calls(ts_conn)["ts5"]["measured_tokens"] == 300


def test_keyword_search_without_match(ts_conn):
    ts4 = _calls(ts_conn)["ts4"]
    assert (ts4["mode"], ts4["match_count"]) == ("search", 0)


def test_tool_sizes_alone_and_derived(ts_conn):
    """list_comments = ts2's 2000 minus get_issue's 800 measured alone."""
    rows = ts_conn.execute(
        "SELECT tool_name, server, tokens, method FROM tool_schema_tokens"
    ).fetchall()
    sizes = {r[0]: r[1:] for r in rows}
    assert sizes == {
        TS_GET: ("linear", 800, "alone"),
        TS_COMMENTS: ("linear", 1200, "derived"),
        "Monitor": ("built-in", 300, "alone"),
    }


def test_measured_call_splits_by_size(ts_conn):
    loads = _loads(ts_conn)
    assert loads[("ts2", TS_GET)] == (800, "measured", 800 * 3)
    assert loads[("ts2", TS_COMMENTS)] == (1200, "measured", 1200 * 3)


def test_estimate_is_capped_at_context_growth(ts_conn):
    """Sizes 800 + 1200 exceed ts3's 1000 growth, so both scale by half."""
    loads = _loads(ts_conn)
    assert loads[("ts3", TS_GET)][:2] == (400, "estimated")
    assert loads[("ts3", TS_COMMENTS)][:2] == (600, "estimated")


def test_never_measured_tool_is_unsized(ts_conn):
    assert _loads(ts_conn)[("ts3", TS_SAVE)] == (None, "unsized", None)


def test_used_after_counts_later_calls_to_the_tool(ts_conn):
    rows = ts_conn.execute(
        "SELECT tool_use_id, used_after FROM tool_search_loads "
        "WHERE tool_name = ? ORDER BY called_at",
        [TS_GET],
    ).fetchall()
    assert rows == [("ts1", 1), ("ts2", 0), ("ts3", 0)]


def test_used_after_ignores_calls_from_another_context(ts_conn):
    """The main thread calls Monitor; subagent A, which loaded it, never does."""
    row = ts_conn.execute(
        "SELECT used_after FROM tool_search_loads WHERE tool_use_id = 'ts5'"
    ).fetchone()
    assert row == (0,)


# --------------------------------------------------------------------------
# ``shared`` and ``derived`` sizes, from a chain of measured calls:
#   c1 loads A + B together            → +1000: neither ever loaded alone
#   c2 loads K alone                    → +300
#   c3 loads A + K                      → +900: A is the only unknown
# A gets 900 - 300 = 600 (derived; c3 beats c1's even split), B keeps
# c1's even split, 500 (shared).
# --------------------------------------------------------------------------

_SHARE_SID = "75000000-0000-0000-0000-000000000002"


def _measured_chain(steps: list[tuple[list[str], int]]) -> list[dict]:
    """Main-thread requests, each making one ToolSearch call alone."""
    lines = [
        ts_result("seed", 0, "none", "seed", [], sid=_SHARE_SID),
        make_user_message(_SHARE_SID, "u", None, ts_at(0.5), "go"),
    ]
    ctx = 10_000
    for i, (tools, growth) in enumerate(steps):
        query = "select:" + ",".join(tools)
        lines += [
            ts_assistant(
                f"c{i}", 1 + 2 * i, [ts_call(f"c{i}", query)], ctx=ctx, sid=_SHARE_SID
            ),
            ts_result(f"c{i}", 2 + 2 * i, f"c{i}", query, tools, sid=_SHARE_SID),
        ]
        ctx += 20 + growth
    lines.append(
        ts_assistant(
            "end",
            2 * len(steps) + 1,
            [{"type": "text", "text": "ok"}],
            ctx=ctx,
            sid=_SHARE_SID,
        )
    )
    return lines


def test_shared_and_derived_sizes():
    with tempfile.TemporaryDirectory() as tmp:
        write_jsonl(
            Path(tmp),
            _SHARE_SID,
            _measured_chain([(["A", "B"], 1000), (["K"], 300), (["A", "K"], 900)]),
        )
        conn = duckdb.connect(":memory:")
        materialize_views(conn, glob_pattern(Path(tmp)), 0, resolve_projects=False)
        rows = conn.execute(
            "SELECT tool_name, tokens, method FROM tool_schema_tokens"
        ).fetchall()
        conn.close()
    assert sorted(rows) == [
        ("A", 600, "derived"),
        ("B", 500, "shared"),
        ("K", 300, "alone"),
    ]
