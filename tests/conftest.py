"""Shared test fixtures and helpers."""

import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient

from introspect.db import materialize_views

LOCK_ERROR_MESSAGE = (
    'IO Error: Could not set lock on file "/tmp/fake.duckdb": '
    "Conflicting lock is held in /tmp/other_proc."
)


@pytest.fixture(autouse=True)
def _isolate_from_outer_git_env(monkeypatch):
    """Drop inherited ``GIT_*`` variables so tests that shell out to git stay
    in their tmp repos.

    A pre-commit hook runs pytest with ``GIT_DIR`` / ``GIT_INDEX_FILE``
    exported; a ``git init`` or ``git config`` in a test would otherwise act
    on the outer repository.
    """
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def mock_locked_db(monkeypatch):
    """Patch duckdb.connect to simulate a 'DB locked by another process' error."""

    def _raise_lock(*args, **kwargs):
        raise duckdb.IOException(LOCK_ERROR_MESSAGE)

    monkeypatch.setattr("introspect.db.duckdb.connect", _raise_lock)
    return _raise_lock


@pytest.fixture(scope="session", autouse=True)
def _prewarm_fts_cache():
    """Detect FTS availability once per session.

    ``introspect.search.fts_available`` calls ``INSTALL fts``, which contacts
    ``extensions.duckdb.org``. In offline/sandboxed environments each attempt
    takes ~80s to fail due to DNS timeouts. Detecting availability once per
    session (instead of once per test) keeps the suite fast.

    Uses a localhost custom repository for the INSTALL probe so the fallback
    fails immediately (no network wait) if the extension isn't already on disk.
    """
    from introspect.search import _fts_cache  # noqa: PLC0415

    conn = duckdb.connect(":memory:")
    try:
        # Fast path: extension already on disk, LOAD succeeds without network
        already_loaded = False
        try:
            conn.execute("LOAD fts")
            already_loaded = True
        except duckdb.IOException:
            pass
        if already_loaded:
            _fts_cache["available"] = True
            return
        # Fallback: try INSTALL with a localhost repo so it fails fast offline
        conn.execute("SET custom_extension_repository = 'http://127.0.0.1:1'")
        try:
            conn.execute("INSTALL fts")
            conn.execute("LOAD fts")
            _fts_cache["available"] = True
        except (duckdb.IOException, duckdb.CatalogException, duckdb.HTTPException):
            _fts_cache["available"] = False
    finally:
        conn.close()


def make_user_message(
    session_id: str,
    uuid: str,
    parent_uuid: str | None,
    timestamp: str,
    content,
    *,
    tool_use_result=None,
    source_tool_uuid: str | None = None,
    is_sidechain: bool = False,
) -> dict:
    """Build a user-type JSONL record."""
    record = {
        "type": "user",
        "timestamp": timestamp,
        "sessionId": session_id,
        "uuid": uuid,
        "parentUuid": parent_uuid,
        "isSidechain": is_sidechain,
        "cwd": "/tmp/test",
        "version": "2.1.0",
        "entrypoint": "cli",
        "gitBranch": "main",
        "message": {"role": "user", "content": content},
    }
    if tool_use_result is not None:
        record["toolUseResult"] = tool_use_result
    if source_tool_uuid is not None:
        record["sourceToolAssistantUUID"] = source_tool_uuid
    return record


def make_assistant_message(
    session_id: str,
    uuid: str,
    parent_uuid: str,
    timestamp: str,
    content: list,
    *,
    model: str = "claude-opus-4-6",
    msg_id: str = "msg1",
    usage: dict | None = None,
    is_sidechain: bool = False,
) -> dict:
    """Build an assistant-type JSONL record."""
    message: dict = {
        "role": "assistant",
        "model": model,
        "id": msg_id,
        "content": content,
    }
    if usage is not None:
        message["usage"] = usage
    return {
        "type": "assistant",
        "timestamp": timestamp,
        "sessionId": session_id,
        "uuid": uuid,
        "parentUuid": parent_uuid,
        "isSidechain": is_sidechain,
        "cwd": "/tmp/test",
        "version": "2.1.0",
        "entrypoint": "cli",
        "gitBranch": "main",
        "requestId": f"req-{uuid}",
        "message": message,
    }


def make_attachment_message(
    session_id: str,
    uuid: str,
    parent_uuid: str | None,
    timestamp: str,
    attachment: dict,
) -> dict:
    """Build an ``type='attachment'`` JSONL record.

    These carry harness-injected context (CLAUDE.md auto-load, @-file
    expansions, the skill menu, MCP instructions, hook output) in the
    ``attachment`` object; ``session_context_loads`` reads them from
    ``raw_data``.
    """
    return {
        "type": "attachment",
        "timestamp": timestamp,
        "sessionId": session_id,
        "uuid": uuid,
        "parentUuid": parent_uuid,
        "isSidechain": False,
        "cwd": "/tmp/test",
        "version": "2.1.0",
        "entrypoint": "cli",
        "gitBranch": "main",
        "attachment": attachment,
    }


def write_jsonl(tmp_dir: Path, session_id: str, lines: list[dict]) -> Path:
    """Write JSONL records to a test file and return the path."""
    jsonl_path = tmp_dir / "projects" / "test-project" / f"{session_id}.jsonl"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return jsonl_path


def glob_pattern(tmp_dir: Path) -> str:
    """Return the JSONL glob pattern for a test temp directory."""
    return str(tmp_dir / "projects" / "**" / "*.jsonl")


def write_codex_rollout(
    tmp_dir: Path,
    session_id: str,
    lines: list[dict],
    *,
    filename: str | None = None,
) -> Path:
    """Write Codex rollout JSONL records, optionally under a custom filename."""
    jsonl_path = (
        tmp_dir
        / "sessions"
        / "2026"
        / "08"
        / "20"
        / f"rollout-{filename or session_id}.jsonl"
    )
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return jsonl_path


def codex_glob_pattern(tmp_dir: Path) -> str:
    """Return the Codex rollout glob pattern for a test temp directory."""
    return str(tmp_dir / "sessions" / "**" / "*.jsonl")


def codex_record(
    record_type: str, payload: dict, timestamp: str = "2026-08-20T10:00:00Z"
) -> dict:
    """Build one ``{timestamp, type, payload}`` Codex rollout record."""
    return {"timestamp": timestamp, "type": record_type, "payload": payload}


def codex_session_meta(
    session_id: str,
    *,
    cwd: str = "/tmp/codex-test",
    cli_version: str = "0.145.0",
    originator: str = "codex-tui",
    model_provider: str = "openai",
    thread_source: str = "user",
    git_branch: str = "main",
) -> dict:
    """Build a Codex ``session_meta`` payload (always line 1 of a rollout)."""
    return {
        "session_id": session_id,
        "id": session_id,
        "cwd": cwd,
        "originator": originator,
        "cli_version": cli_version,
        "source": "cli",
        "thread_source": thread_source,
        "model_provider": model_provider,
        "git": {"commit_hash": "abc123", "branch": git_branch, "repository_url": ""},
    }


def codex_turn_context(turn_id: str, model: str = "gpt-5.6-terra") -> dict:
    """Build a Codex ``turn_context`` payload."""
    return {"turn_id": turn_id, "model": model, "cwd": "/tmp/codex-test"}


def write_codex_session(
    tmp_dir: Path, session_id: str, timestamp: str = "2026-08-20T10:00:00Z"
) -> Path:
    """Write a minimal single-turn Codex rollout fixture."""
    lines = [
        codex_record("session_meta", codex_session_meta(session_id), timestamp),
        codex_record("turn_context", codex_turn_context("turn-1"), timestamp),
        codex_record(
            "event_msg",
            {"type": "user_message", "message": "please fix", "text_elements": []},
            timestamp,
        ),
    ]
    return write_codex_rollout(tmp_dir, session_id, lines)


def write_codex_parent_nested_replay(tmp_dir: Path, session_id: str) -> None:
    """Write parent and nested rollouts sharing one replayed response."""
    parent_lines = [
        codex_record("session_meta", codex_session_meta(session_id)),
        codex_record("turn_context", codex_turn_context("turn-parent")),
        codex_record(
            "event_msg",
            {"type": "user_message", "message": "parent prompt", "text_elements": []},
        ),
        codex_record(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "id": "msg-parent",
                "content": [{"type": "output_text", "text": "parent answer"}],
            },
        ),
    ]
    nested_lines = [
        codex_record(
            "session_meta",
            codex_session_meta(session_id, thread_source="subagent"),
        ),
        codex_record("turn_context", codex_turn_context("turn-child")),
        codex_record(
            "event_msg",
            {
                "type": "user_message",
                "message": "subagent prompt",
                "text_elements": [],
            },
        ),
        codex_record(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "id": "msg-parent",
                "content": [{"type": "output_text", "text": "parent answer"}],
            },
        ),
        codex_record(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "id": "msg-child",
                "content": [{"type": "output_text", "text": "subagent answer"}],
            },
        ),
    ]
    write_codex_rollout(tmp_dir, session_id, parent_lines, filename="01-parent")
    write_codex_rollout(tmp_dir, session_id, nested_lines, filename="02-nested")


# ---------------------------------------------------------------------------
# Cache-TTL fixture builders
#
# Shared by ``test_cache_ttl``, ``test_cli`` and ``test_mcp_tools`` — token
# counts and gaps are round numbers so an expected cost can be worked out by
# hand from ``pricing._PRICING`` instead of snapshotted from the code.
# ---------------------------------------------------------------------------

TTL_MODEL = "claude-opus-4-6"
TTL_T0 = datetime.fromisoformat("2026-04-21T09:00:00+00:00")


def ttl_ts(moment: datetime) -> str:
    """Render a datetime the way Claude Code stamps its JSONL records."""
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def ttl_usage(
    *, read: int, create: int, ttl: str | None = "5m", inp: int = 10, out: int = 20
) -> dict:
    """Usage block with an optional nested 5m/1h split.

    ``ttl=None`` reproduces the legacy schema — ``cache_creation_input_tokens``
    with no ``cache_creation`` sub-object — which bills at the 5m rate.
    """
    usage: dict = {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": create,
    }
    if ttl is not None:
        usage["cache_creation"] = {
            "ephemeral_5m_input_tokens": create if ttl == "5m" else 0,
            "ephemeral_1h_input_tokens": create if ttl == "1h" else 0,
        }
    return usage


def ttl_turn(
    session_id: str,
    n: int,
    at: datetime,
    *,
    prompt: str = "go",
    read: int,
    create: int,
    ttl: str | None = "5m",
    inp: int = 10,
    out: int = 20,
) -> list[dict]:
    """One user prompt plus the assistant reply it triggered.

    The first prompt carries a ``toolUseResult`` so ``read_json_auto`` infers
    that column; without it the raw-messages load fails to bind.
    """
    return [
        make_user_message(
            session_id,
            f"u{n}",
            f"a{n - 1}" if n > 1 else None,
            ttl_ts(at),
            prompt,
            tool_use_result={"content": "seed"} if n == 1 else None,
        ),
        make_assistant_message(
            session_id,
            f"a{n}",
            f"u{n}",
            ttl_ts(at + timedelta(seconds=1)),
            [{"type": "text", "text": f"reply {n}"}],
            model=TTL_MODEL,
            msg_id=f"msg{n}",
            usage=ttl_usage(read=read, create=create, ttl=ttl, inp=inp, out=out),
        ),
    ]


@contextmanager
def ttl_materialized(tmp_dir: Path, session_id: str, lines: list[dict]):
    """Write ``lines`` and yield an in-memory DB materialized over them."""
    write_jsonl(tmp_dir, session_id, lines)
    conn = duckdb.connect(":memory:")
    materialize_views(conn, glob_pattern(tmp_dir), 0, resolve_projects=False)
    try:
        yield conn
    finally:
        conn.close()


# ``host_guard`` (see introspect.api.main) only accepts loopback Host headers,
# which is what makes DNS rebinding against the local server fail.
# TestClient's default base URL is ``http://testserver``, so every test client
# has to speak as a local browser would or it gets a 400 before reaching a
# route.
LOOPBACK_BASE_URL = "http://127.0.0.1:8347"


def local_client(app, *, raise_server_exceptions: bool = True) -> TestClient:
    """``TestClient`` with a loopback Host header.

    ``raise_server_exceptions=False`` is what a real browser sees: Starlette's
    ``ServerErrorMiddleware`` sends the 500 response *and then* re-raises, and
    only tests that want to assert on that response need the re-raise
    suppressed. Everything else keeps the default, so a genuine crash still
    fails the test loudly instead of arriving as a 500 assertion.
    """
    return TestClient(
        app,
        base_url=LOOPBACK_BASE_URL,
        raise_server_exceptions=raise_server_exceptions,
    )


def nested_type_sql(payload_chars: int) -> list[tuple[str, str]]:
    """``(label, sql)`` probes that hide `payload_chars` inside a nested type.

    DuckDB returns LIST as ``list``, STRUCT and MAP as ``dict`` and BLOB as
    ``bytes`` — Python objects with no width the size caps can see. Each of
    these used to be counted as one flat cell and serialized in full;
    ``execute_bounded`` normalizes cells to their wire form before measuring
    them, which is what closes the bypass. Shared so a shape added here
    reaches both the HTTP and the MCP guard.
    """
    payload = f"repeat('x', {payload_chars})"
    return [
        ("list", f"SELECT list({payload}) FROM range(300)"),
        ("struct", f"SELECT {{'a': {payload}}}"),
        ("map", f"SELECT map([1], [{payload}])"),
        ("nested_list", f"SELECT [[{payload}]]"),
        ("blob", f"SELECT {payload}::BLOB"),
    ]


def require_fts(conn: duckdb.DuckDBPyConnection) -> None:
    """Skip the calling test when the FTS extension cannot be loaded."""
    from introspect.search import fts_available  # noqa: PLC0415

    if not fts_available(conn):
        pytest.skip("FTS extension unavailable")


# --------------------------------------------------------------------------
# ToolSearch fixture: one session, every token figure checkable by hand.
#
# Main thread (context per request, 20 output tokens each):
#   m1 10_000  ToolSearch ts1 select:get_issue            → m2 10_820: +800
#   m2 10_820  calls get_issue
#   m3 11_000  ToolSearch ts2 select:get_issue,list_comments → m4 13_020: +2000
#   m4 13_020  ToolSearch ts3 (3 tools) + a parallel Bash → m5 14_040: +1000
#   m5 14_040  ToolSearch ts4 keyword "zzz nothing", no match → m6 14_100: +40
#   m6 14_100  done
# Subagent A: s1 3_000 ToolSearch ts5 select:Monitor → s2 3_320: +300.
# Subagent B runs between A's two requests at 50_000 context, so a
# session-wide sidechain chain would mis-measure ts5.
# --------------------------------------------------------------------------

TS_SID = "75000000-0000-0000-0000-000000000001"
TS_T0 = datetime.fromisoformat("2026-04-21T09:00:00+00:00")
TS_GET = "mcp__linear__get_issue"
TS_COMMENTS = "mcp__linear__list_comments"
TS_SAVE = "mcp__linear__save_issue"


def ts_at(seconds: float) -> str:
    return ttl_ts(TS_T0 + timedelta(seconds=seconds))


def ts_assistant(
    n: str,
    at: float,
    content: list,
    *,
    ctx: int,
    sidechain: bool = False,
    sid: str = TS_SID,
) -> dict:
    """Assistant request whose context (input + cache read) is exactly ``ctx``."""
    return make_assistant_message(
        sid,
        f"a-{n}",
        f"p-{n}",
        ts_at(at),
        content,
        model=TTL_MODEL,
        msg_id=f"msg-{n}",
        usage=ttl_usage(read=ctx - 10, create=0, inp=10, out=20),
        is_sidechain=sidechain,
    )


def ts_call(tool_id: str, query: str) -> dict:
    return {
        "type": "tool_use",
        "id": tool_id,
        "name": "ToolSearch",
        "input": {"query": query},
    }


def ts_result(
    n: str,
    at: float,
    tool_id: str,
    query: str,
    matches: list[str],
    *,
    sid: str = TS_SID,
    **kw,
) -> dict:
    return make_user_message(
        sid,
        f"r-{n}",
        None,
        ts_at(at),
        [
            {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": [
                    {"type": "tool_reference", "tool_name": m} for m in matches
                ],
            }
        ],
        tool_use_result={
            "matches": matches,
            "query": query,
            "total_deferred_tools": 50,
        },
        **kw,
    )


def _plain_result(n: str, at: float, tool_id: str, text: str) -> dict:
    return make_user_message(
        TS_SID,
        f"r-{n}",
        None,
        ts_at(at),
        [{"type": "tool_result", "tool_use_id": tool_id, "content": text}],
    )


def write_tool_search_session(tmp_dir: Path) -> None:
    """Write the ToolSearch fixture session and its two subagents."""
    pick3 = f"select:{TS_GET},{TS_COMMENTS},{TS_SAVE}"
    pick2 = f"select:{TS_GET},{TS_COMMENTS}"
    main = [
        ts_result("0", 0, "none", "seed", []),  # infers toolUseResult's type
        make_user_message(TS_SID, "u-1", None, ts_at(0.5), "triage the ticket"),
        ts_assistant("m1", 1, [ts_call("ts1", f"select:{TS_GET}")], ctx=10_000),
        ts_result("ts1", 2, "ts1", f"select:{TS_GET}", [TS_GET]),
        ts_assistant(
            "m2",
            3,
            [{"type": "tool_use", "id": "g1", "name": TS_GET, "input": {"id": "X-1"}}],
            ctx=10_820,
        ),
        _plain_result("g1", 4, "g1", "issue body"),
        ts_assistant("m3", 5, [ts_call("ts2", pick2)], ctx=11_000),
        ts_result("ts2", 6, "ts2", pick2, [TS_GET, TS_COMMENTS]),
        ts_assistant(
            "m4",
            7,
            [
                ts_call("ts3", pick3),
                {
                    "type": "tool_use",
                    "id": "b1",
                    "name": "Bash",
                    "input": {"command": "ls"},
                },
            ],
            ctx=13_020,
        ),
        ts_result("ts3", 8, "ts3", pick3, [TS_GET, TS_COMMENTS, TS_SAVE]),
        _plain_result("b1", 8.5, "b1", "file list"),
        ts_assistant("m5", 9, [ts_call("ts4", "zzz nothing")], ctx=14_040),
        ts_result("ts4", 10, "ts4", "zzz nothing", []),
        # Monitor was loaded only by subagent A; this call must not count
        # as A's load being used.
        ts_assistant(
            "m6",
            11,
            [{"type": "tool_use", "id": "mon", "name": "Monitor", "input": {}}],
            ctx=14_100,
        ),
    ]
    write_jsonl(tmp_dir, TS_SID, main)

    agent_a = [
        make_user_message(TS_SID, "ua", None, ts_at(1.2), "watch", is_sidechain=True),
        ts_assistant(
            "s1", 1.5, [ts_call("ts5", "select:Monitor")], ctx=3_000, sidechain=True
        ),
        ts_result("ts5", 2.5, "ts5", "select:Monitor", ["Monitor"], is_sidechain=True),
        ts_assistant(
            "s2", 3.5, [{"type": "text", "text": "ok"}], ctx=3_320, sidechain=True
        ),
    ]
    agent_b = [
        make_user_message(TS_SID, "ub", None, ts_at(1.8), "read", is_sidechain=True),
        ts_assistant(
            "b1", 2.0, [{"type": "text", "text": "big"}], ctx=50_000, sidechain=True
        ),
        ts_assistant(
            "b2", 4.0, [{"type": "text", "text": "big"}], ctx=50_100, sidechain=True
        ),
    ]
    for name, lines in (("agent-a", agent_a), ("agent-b", agent_b)):
        path = tmp_dir / "projects" / "test-project" / TS_SID / "subagents"
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"{name}.jsonl").open("w") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")


# --------------------------------------------------------------------------
# MCP output fixture: result sizes per call, hand-checkable.
#
#   call  tool                       result                      chars  images
#   o1    mcp__linear__get_issue     string                        100       0
#   o2    mcp__linear__list_issues   text blocks 300 + 200         500       0
#   o3    mcp__chrome__screenshot    image + text 50                50       1
#   o4    mcp__linear__get_issue     error string "boom"             4       0
#   o5    Bash                       string (not MCP)             1000       0
#   o6    mcp__linear__save_issue    no result logged             NULL       0
#   o7    mcp__linear__list_comments empty block, Codex-style
#                                    toolUseResult string           70       0
#
# linear: 5 calls, sized 100/500/4/70 → total 674, min 4, median 85,
# mean 169 (168.5 rounded), max 500.
#
# A second session (MO_SID2) makes an mcp__docs__fetch call returning 600
# chars and a Codex-style mcp__docs__search whose toolUseResult is a list of
# input_text blocks (40 chars): a smaller total (640) than MO_SID's 724 but a
# larger single result, so sorting by total and by max order them differently.
# --------------------------------------------------------------------------

MO_SID = "76000000-0000-0000-0000-000000000001"
MO_SID2 = "76000000-0000-0000-0000-000000000002"


def _mo_call(n: int, tool_id: str, name: str, sid: str = MO_SID) -> dict:
    return make_assistant_message(
        sid,
        f"mo-a{n}",
        "mo-u0",
        f"2026-01-20T10:00:{n:02d}.000Z",
        [{"type": "tool_use", "id": tool_id, "name": name, "input": {"q": n}}],
        msg_id=f"mo-msg{n}",
    )


def _mo_result(n: int, block: dict, sid: str = MO_SID, **kw) -> dict:
    return make_user_message(
        sid,
        f"mo-u{n}",
        None,
        f"2026-01-20T10:00:{n:02d}.500Z",
        [{"type": "tool_result", **block}],
        **kw,
    )


def write_mcp_output_session(tmp_dir: Path) -> None:
    """Write the MCP output fixture session (see the table above)."""
    text = [{"type": "text", "text": "a" * 300}, {"type": "text", "text": "b" * 200}]
    image = {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
    lines = [
        make_user_message(MO_SID, "mo-u0", None, "2026-01-20T10:00:00.000Z", "go"),
        _mo_call(1, "o1", "mcp__linear__get_issue"),
        _mo_result(1, {"tool_use_id": "o1", "content": "x" * 100}),
        _mo_call(2, "o2", "mcp__linear__list_issues"),
        _mo_result(2, {"tool_use_id": "o2", "content": text}),
        _mo_call(3, "o3", "mcp__chrome__screenshot"),
        _mo_result(
            3,
            {
                "tool_use_id": "o3",
                "content": [image, {"type": "text", "text": "c" * 50}],
            },
        ),
        _mo_call(4, "o4", "mcp__linear__get_issue"),
        _mo_result(4, {"tool_use_id": "o4", "content": "boom", "is_error": True}),
        _mo_call(5, "o5", "Bash"),
        _mo_result(5, {"tool_use_id": "o5", "content": "z" * 1000}),
        _mo_call(6, "o6", "mcp__linear__save_issue"),
        _mo_call(7, "o7", "mcp__linear__list_comments"),
        _mo_result(7, {"tool_use_id": "o7"}, tool_use_result="y" * 70),
    ]
    write_jsonl(tmp_dir, MO_SID, lines)
    write_jsonl(
        tmp_dir,
        MO_SID2,
        [
            make_user_message(MO_SID2, "mo-u0", None, "2026-01-20T09:00:00.000Z", "go"),
            _mo_call(8, "p1", "mcp__docs__fetch", MO_SID2),
            _mo_result(8, {"tool_use_id": "p1", "content": "d" * 600}, MO_SID2),
            _mo_call(9, "p2", "mcp__docs__search", MO_SID2),
            _mo_result(
                9,
                {"tool_use_id": "p2"},
                MO_SID2,
                tool_use_result=[{"type": "input_text", "text": "e" * 40}],
            ),
        ],
    )
