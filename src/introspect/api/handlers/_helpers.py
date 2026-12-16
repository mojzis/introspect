"""Shared helpers, constants, and template setup for route handlers."""

import json
import logging
import re
from pathlib import Path, PurePosixPath

import duckdb
import nolegend
from fastapi import Request
from fastapi.templating import Jinja2Templates

from introspect.sql_fragments import (
    COMMAND_LIST_SUBQUERY,
    COST_EXPR_SQL,
    FILE_READS_SUBQUERY,
    FILE_WRITES_SUBQUERY,
    OBVIOUS_COMMANDS,
    OBVIOUS_COMMANDS_SQL,
    SESSION_COST_SUBQUERY,
    TOOL_COUNTS_SUBQUERY,
    TOOL_COUNTS_WITH_ERRORS_SUBQUERY,
    _build_session_cost_subquery,
)

# Re-exported from ``introspect.sql_fragments`` for backwards compatibility
# with handler call sites.  See that module for definitions.
__all__ = [
    "COMMAND_LIST_SUBQUERY",
    "FILE_READS_SUBQUERY",
    "FILE_WRITES_SUBQUERY",
    "OBVIOUS_COMMANDS",
    "OBVIOUS_COMMANDS_SQL",
    "SESSION_COST_SUBQUERY",
    "TOOL_COUNTS_SUBQUERY",
    "TOOL_COUNTS_WITH_ERRORS_SUBQUERY",
    "_build_session_cost_subquery",
    "build_provider_summaries",
]

log = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# Single-element list lets us flip the flag without a ``global`` statement
# (and without exposing a settable module attribute).
_chart_template_activated: list[bool] = [False]


def ensure_chart_template() -> None:
    """Register nolegend's "tufte" template the first time a chart is built.

    Doing it here rather than at import keeps module import side-effect-free
    so importing a handler from a CLI or test that doesn't render charts
    doesn't mutate Plotly's default-template state.
    """
    if not _chart_template_activated[0]:
        nolegend.activate()
        _chart_template_activated[0] = True


def path_basename(path: str | None) -> str:
    """Best-effort POSIX basename of an arbitrary path string."""
    if not path:
        return "(unknown)"
    return PurePosixPath(path).name or path


def safe_json(raw: str | None) -> dict:
    """Parse JSON, returning an empty dict on failure."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def build_provider_summaries(
    db: duckdb.DuckDBPyConnection,
) -> list[dict[str, object]]:
    """Return canonical session and cost totals grouped by provider."""
    rows = db.execute(
        """
        SELECT provider, COUNT(*) AS sessions,
               COALESCE(SUM(cost_usd), 0.0) AS cost_usd
        FROM session_stats
        WHERE provider IS NOT NULL
        GROUP BY provider
        ORDER BY provider
        """
    ).fetchall()
    return [
        {
            "provider": row[0],
            "sessions": int(row[1]),
            "cost": format_cost(float(row[2] or 0.0)),
        }
        for row in rows
    ]


SESSIONS_PER_PAGE_DEFAULT = 50
SESSIONS_PAGE_SIZES = [25, 50, 100, 200]

# Allowed sort columns for sessions page (resolved against session_stats ss).
SESSIONS_SORT_COLS = {
    "started_at": "ss.started_at",
    "duration": "ss.duration",
    "user_msgs": "ss.user_messages",
    "asst_msgs": "ss.assistant_messages",
    "tool_calls": "ss.tool_count",
    "model": "ss.model",
    "project": "ss.project",
    "branch": "ss.git_branch",
    "provider": "ss.provider",
    "title": "ss.first_prompt",
    "files_read": "ss.files_read",
    "files_edited": "ss.files_edited",
    "files_read_only": "ss.files_read_only",
    "files_outside": "ss.files_outside",
    "cost": "ss.cost_usd",
}
SESSIONS_SORT_DEFAULT = "started_at"

# Messages tab of the session detail page. Long sessions run to tens of
# thousands of content blocks; rendering them all pins the server on string
# building and the browser on layout, so the tab pages server-side.
MESSAGES_PER_PAGE_DEFAULT = 1000
MESSAGES_PAGE_SIZES = [250, 500, 1000, 2000]

RAW_PER_PAGE = 20


def parse_page(raw: str) -> int:
    """Coerce a ``?page=`` query value to a 1-based page number.

    Anything that isn't a positive integer — blank, ``abc``, ``-1`` — reads
    as page 1. Handlers clamp the upper end against the real row count.
    """
    return max(1, int(raw)) if raw.strip().isdigit() else 1


def parse_page_size(raw: str, default: int) -> int:
    """Coerce a ``?page_size=`` query value, falling back to ``default``.

    Handlers snap the result onto their own allowed set, so a syntactically
    valid but unsupported size is still safe.
    """
    return int(raw) if raw.strip().isdigit() else default


_XML_TAG_RE = re.compile(r"<[^>]+>")
# <command-message> duplicates the <command-name> for slash-command / skill
# invocations (e.g. "<command-name>marimo-pair</command-name>"
# "<command-message>/marimo-pair</command-message>"), so drop it entirely
# instead of leaving the repeated name in the title.
_COMMAND_MESSAGE_RE = re.compile(r"<command-message>.*?</command-message>", re.DOTALL)


def clean_title(raw: str) -> str:
    """Strip all XML-style tags from session titles."""
    without_msg = _COMMAND_MESSAGE_RE.sub("", raw)
    # Replace tags with a space so adjacent block contents don't run together
    # (e.g. "<command-name>commit</command-name><command-args>fix</command-args>"
    # becomes "commit fix", not "commitfix"); then collapse whitespace runs.
    detagged = _XML_TAG_RE.sub(" ", without_msg)
    return " ".join(detagged.split())


def is_htmx(request: Request) -> bool:
    """True when HTMX issued this request.

    HTMX sets ``HX-Request`` on every request it makes. This is the single
    place that header is interpreted — :func:`parent` picks a template with
    it, and :mod:`introspect.api.errors` picks an error representation with
    it, so the two can never disagree about what an HTMX request is.
    """
    return bool(request.headers.get("HX-Request"))


def parent(request: Request) -> str:
    """Return the base template: full page for normal requests, partial for HTMX."""
    return "partial.html" if is_htmx(request) else "base.html"


def conn(request: Request):
    """Get the DuckDB connection from request state."""
    return request.state.conn


def fetch_dicts(
    db: duckdb.DuckDBPyConnection, sql: str, params: dict | None = None
) -> list[dict]:
    """Run ``sql`` and return its rows as column-keyed dicts."""
    cursor = db.execute(sql, params or {})
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


DEFAULT_PAGE_SIZE = 50


_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HOUR_RE = re.compile(r"^([01]\d|2[0-3])$")


def parse_day(day_str: str) -> str:
    """Validate a YYYY-MM-DD day string.

    A pattern check is sufficient — the validated string is bound as a
    DuckDB query parameter (not interpolated), and DuckDB rejects a
    non-date string with a clear error if one slips through. We don't
    parse to a Python date because :class:`datetime.date` carries no
    timezone, and the column is compared as a SQL ``DATE`` regardless.

    Raises :class:`ValueError` on bad input — HTTP handlers translate
    that to a 400 at the route boundary.
    """
    if not _DAY_RE.match(day_str):
        raise ValueError("Invalid day format")  # noqa: TRY003
    return day_str


def parse_hour(hour_str: str) -> str:
    """Validate a two-digit 00-23 hour string.

    Raises :class:`ValueError` on bad input.
    """
    if not _HOUR_RE.match(hour_str):
        raise ValueError("Invalid hour format")  # noqa: TRY003
    return hour_str


def build_cost_attribution_sql(amc_filter: str = "") -> str:
    """Build the full cost-attribution query used by both cost views.

    The result query yields one row per deduped assistant message with the
    bloat classifier inputs attached (``user_block_type``, ``tool_name``,
    ``tool_input``). Two consumers share this query:

    * ``_build_cost_context`` (session-detail Cost tab) — scopes to one
      session via ``WHERE session_id = ?``.
    * ``_build_huge_reads_split`` (Cost Overview) — runs unscoped across
      every session, optionally narrowed to a timestamp window.

    Keeping the classifier CTE in one place means the two paths can't drift
    — "huge reads" on the overview must agree with what the session-detail
    Cost tab calls Read-category cache creation.

    Args:
        amc_filter: a SQL ``WHERE`` clause (including the keyword) to scope
            the inner ``assistant_message_costs`` read, e.g.
            ``"WHERE session_id = ?"`` or
            ``"WHERE timestamp >= ? AND timestamp < ?"``.
            Empty string means "all sessions". Trusted call sites only —
            never user input; placeholders are bound by the caller via
            ``db.execute(sql, params)``.

    The returned SQL yields columns:
        session_id, uuid, timestamp, is_sidechain, model,
        input_tokens, output_tokens, cache_read_tokens, cc_total,
        cache_creation_5m, cache_creation_1h,
        user_block_type, tool_name, tool_input
    """
    amc_cte = f"WITH amc AS (SELECT * FROM assistant_message_costs {amc_filter})"  # noqa: S608
    return amc_cte + _COST_ATTRIBUTION_STATIC_TAIL


# Static tail of the cost-attribution SQL — the only variable part is the
# ``amc`` CTE's WHERE clause (handled by :func:`build_cost_attribution_sql`),
# so the rest lives in one place as a module constant.
_COST_ATTRIBUTION_STATIC_TAIL = """,
        parent_blocks AS (
            SELECT
                amc.uuid AS amc_uuid,
                json_extract_string(
                    u.message, '$.content[' || i.idx || '].type'
                ) AS block_type,
                json_extract_string(
                    u.message, '$.content[' || i.idx || '].tool_use_id'
                ) AS block_tool_use_id,
                i.idx AS block_idx
            FROM amc
            JOIN raw_messages u
              ON u.uuid = amc.parent_uuid AND u.type = 'user'
              AND json_array_length(json_extract(u.message, '$.content')) > 0,
              generate_series(
                  0,
                  CAST(json_array_length(
                      json_extract(u.message, '$.content')
                  ) - 1 AS BIGINT)
              ) AS i(idx)
        ),
        chosen_block AS (
            -- Prefer a tool_result block (any index) over a text block.
            SELECT amc_uuid,
                   FIRST(block_type ORDER BY
                         CASE WHEN block_type = 'tool_result' THEN 0 ELSE 1 END,
                         block_idx) AS user_block_type,
                   FIRST(block_tool_use_id ORDER BY
                         CASE WHEN block_type = 'tool_result' THEN 0 ELSE 1 END,
                         block_idx) AS tool_use_id
            FROM parent_blocks
            GROUP BY amc_uuid
        )
        SELECT
            amc.session_id::VARCHAR AS session_id,
            amc.uuid::VARCHAR AS uuid,
            amc.timestamp,
            amc.is_sidechain,
            amc.model,
            amc.input_tokens,
            amc.output_tokens,
            amc.cache_read_tokens,
            amc.cache_creation_tokens AS cc_total,
            amc.cache_creation_5m,
            amc.cache_creation_1h,
            cb.user_block_type,
            tc.tool_name,
            tc.tool_input
        FROM amc
        LEFT JOIN chosen_block cb ON cb.amc_uuid = amc.uuid
        LEFT JOIN tool_calls tc ON tc.tool_use_id = cb.tool_use_id
        ORDER BY amc.timestamp
"""


def format_duration(total_seconds: float) -> str:
    """Format seconds as M:SS string."""
    secs = int(total_seconds)
    return f"{secs // 60}:{secs % 60:02d}"


# Columns selected by SESSION_INFO_SELECT (positional, resolved against
# the ``session_stats ss`` rollup table/view).  All per-session aggregates
# already live in ``session_stats`` so the listing query needs no joins.
SESSION_INFO_SELECT = """
    ss.session_id,
    ss.started_at,
    ss.ended_at,
    ss.duration,
    ss.user_messages,
    ss.assistant_messages,
    ss.model,
    ss.project,
    ss.git_branch,
    ss.provider,
    ss.first_prompt,
    ss.tool_count,
    ss.files_read,
    ss.files_edited,
    ss.files_read_only,
    ss.files_outside,
    ss.commands,
    ss.cost_usd,
    ss.has_long_context
"""

_EMPTY_SESSION_INFO: dict[str, object] = {
    "date": "",
    "start_time": "",
    "end_time": "",
    "duration": "",
    "user_msgs": 0,
    "asst_msgs": 0,
    "model": "",
    "project": "",
    "branch": "",
    "provider": "",
    "title": "",
    "tool_count": 0,
    "files_read": 0,
    "files_edited": 0,
    "files_read_only": 0,
    "files_outside": 0,
    "commands": "",
    "cost_usd": None,
    "cost": "—",
    "has_long_context": False,
}


_COST_DISPLAY_THRESHOLD = 0.01


def format_cost(value: float | None) -> str:
    """Render a USD cost the way the sessions list / cost tab want it.

    Returns ``"—"`` for unknown / null / negative, ``"<$0.01"`` for sub-cent
    costs, ``"$0.00"`` for exact zero, and ``"$0.42"`` style otherwise.
    """
    if value is None or value < 0:
        return "—"
    if value == 0:
        return "$0.00"
    if value < _COST_DISPLAY_THRESHOLD:
        return "<$0.01"
    return f"${value:.2f}"


def session_row_to_dict(row: tuple) -> dict:
    """Convert a SESSION_INFO_SELECT row to a template-friendly dict."""
    (
        session_id,
        started_at,
        ended_at,
        duration,
        user_msgs,
        asst_msgs,
        model,
        project,
        git_branch,
        provider,
        first_prompt,
        tool_count,
        files_read,
        files_edited,
        files_read_only,
        files_outside,
        commands,
        cost_usd,
        has_long_context,
    ) = row
    dur_str = format_duration(duration.total_seconds()) if duration else ""
    cost_value = float(cost_usd) if cost_usd is not None else None
    return {
        "id": session_id,
        "date": str(started_at)[5:10] if started_at else "",
        "start_time": str(started_at)[11:16] if started_at else "",
        "end_time": str(ended_at)[11:16] if ended_at else "",
        "duration": dur_str,
        "user_msgs": user_msgs or 0,
        "asst_msgs": asst_msgs or 0,
        "model": model or "",
        "project": project or "",
        "branch": git_branch or "",
        "provider": provider or "",
        "title": clean_title(first_prompt or "")[:120],
        "tool_count": tool_count or 0,
        "files_read": files_read or 0,
        "files_edited": files_edited or 0,
        "files_read_only": files_read_only or 0,
        "files_outside": files_outside or 0,
        "commands": commands or "",
        "cost_usd": cost_value,
        "cost": format_cost(cost_value),
        "has_long_context": bool(has_long_context),
    }


def escape_ilike(s: str) -> str:
    """Escape ILIKE special characters so they match literally."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def fetch_distinct_projects(
    db: duckdb.DuckDBPyConnection,
) -> list[str]:
    """Return sorted list of distinct project names."""
    rows = db.execute("""
        SELECT DISTINCT project
        FROM logical_sessions
        WHERE project IS NOT NULL
        ORDER BY project
    """).fetchall()
    return [r[0] for r in rows]


_EMPTY_TOKEN_USAGE: dict = {
    "input": 0,
    "output": 0,
    "cache_read": 0,
    "cache_creation": 0,
    "cache_creation_5m": 0,
    "cache_creation_1h": 0,
    "cost_usd": 0.0,
    "cost": "—",
}

_AUTO_REVIEW_MODEL = "codex-auto-review"


def _query_token_usage(
    db: duckdb.DuckDBPyConnection,
    *,
    session_id: str | None = None,
    model: str | None = None,
    exclude_model: str | None = None,
) -> tuple[dict, int]:
    """Return token usage and request count for an optional model slice."""
    filters: list[str] = []
    params: list[str] = []
    if session_id is not None:
        filters.append("session_id = ?")
        params.append(session_id)
    if model is not None:
        filters.append("model = ?")
        params.append(model)
    if exclude_model is not None:
        filters.append("(model IS NULL OR model <> ?)")
        params.append(exclude_model)
    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

    row = db.execute(
        f"""
        SELECT
            COUNT(*),
            COALESCE(SUM(input_tokens), 0),
            COALESCE(SUM(output_tokens), 0),
            COALESCE(SUM(cache_read_tokens), 0),
            COALESCE(SUM(cache_creation_tokens), 0),
            COALESCE(SUM(cache_creation_5m), 0),
            COALESCE(SUM(cache_creation_1h), 0),
            COALESCE(SUM({COST_EXPR_SQL}), 0) / 1e6
        FROM assistant_message_costs
        {where_clause}
        """,  # noqa: S608
        params,
    ).fetchone()

    if row is None:  # pragma: no cover - ungrouped aggregate always yields
        return dict(_EMPTY_TOKEN_USAGE), 0

    calls, in_tok, out_tok, cache_read, cc_tok, cc_5m, cc_1h, cost = row
    cost_usd = float(cost or 0.0)
    return (
        {
            "input": int(in_tok or 0),
            "output": int(out_tok or 0),
            "cache_read": int(cache_read or 0),
            "cache_creation": int(cc_tok or 0),
            "cache_creation_5m": int(cc_5m or 0),
            "cache_creation_1h": int(cc_1h or 0),
            "cost_usd": cost_usd,
            "cost": format_cost(cost_usd),
        },
        int(calls or 0),
    )


def fetch_token_usage(
    db: duckdb.DuckDBPyConnection,
    *,
    session_id: str | None = None,
    exclude_model: str | None = None,
) -> dict:
    """Fetch deduped token usage + estimated $ cost.

    Reads from ``assistant_message_costs`` (deduped by ``message.id``) so
    callers don't need to know about the raw_messages duplication bug.

    Cost is summed in DuckDB via ``COST_EXPR_SQL``, which prices each row at
    its own model's rates and applies the legacy cache_creation fallback
    *per row* — the same expression the sessions list and the MCP
    ``get_session`` block use, so no two surfaces can quote different totals
    for one session. (Folding that fallback into per-model aggregates
    instead drops the legacy tokens entirely whenever the same model also
    logged a modern record in that session.)

    Always returns a dict (empty totals + ``"—"`` cost when the query fails
    or there is no data) so templates don't need ``or {}`` guards.
    """
    try:
        usage, _calls = _query_token_usage(
            db, session_id=session_id, exclude_model=exclude_model
        )
    except duckdb.CatalogException:
        # Lazy-mode read connections may not yet have the derived view; the
        # caller can still render with empty totals.  Any other failure is a
        # bug we want to surface, not a zeroed-out template.
        log.warning("assistant_message_costs view missing", exc_info=True)
        return dict(_EMPTY_TOKEN_USAGE)
    else:
        return usage


def fetch_auto_review_usage(
    db: duckdb.DuckDBPyConnection,
    *,
    session_id: str | None = None,
) -> dict:
    """Fetch the session's exact Auto Review request and token totals."""
    try:
        usage, calls = _query_token_usage(
            db, session_id=session_id, model=_AUTO_REVIEW_MODEL
        )
    except duckdb.CatalogException:
        log.warning("assistant_message_costs view missing", exc_info=True)
        usage, calls = dict(_EMPTY_TOKEN_USAGE), 0
    usage["calls"] = calls
    return usage
