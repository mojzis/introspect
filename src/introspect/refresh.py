"""Background refresh loop for keeping the materialized DB in sync with JSONL files."""

from __future__ import annotations

import asyncio
import contextlib
import glob
import logging
import os
import re
import shutil
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import Enum, StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import duckdb

from introspect.db import (
    DEFAULT_CODEX_GLOB,
    DEFAULT_DB_PATH,
    DEFAULT_JSONL_GLOB,
    WINDOW_MTIME_GUARD_DAYS,
    has_compatible_materialized_db,
    materialize_views,
)
from introspect.search import build_search_corpus, build_search_index

if TYPE_CHECKING:
    from fastapi import FastAPI

log = logging.getLogger(__name__)


# Allowed tokens for the refresh-window picker. Owned by this module because
# both the background loop and the HTTP handler need them; placing them here
# keeps the dependency direction (handler -> refresh) one-way.
VALID_WINDOWS = frozenset({"1", "7", "30", "month"})
DEFAULT_WINDOW = "30"
_CUSTOM_WINDOW_RE = re.compile(r"(?:0|[1-9][0-9]*)\Z")
# Days returned for fixed-length tokens. ``"month"`` is computed at call time.
_FIXED_WINDOW_DAYS: dict[str, int] = {"1": 1, "7": 7, "30": 30}

# Cold-start discovery is deliberately bounded.  A mtime guard band keeps a
# recently written Claude transcript whose timestamps lag its file mtime in
# the preview; Codex has stable YYYY/MM/DD partitions, so it does not need to
# scan the entire tree for the common case.
MAX_COLD_START_CANDIDATES = 10_000
CLAUDE_MTIME_GUARD_DAYS = WINDOW_MTIME_GUARD_DAYS


class LoadingPhase(StrEnum):
    """Lifecycle phases visible to the web UI and startup diagnostics."""

    DISCOVERING = "discovering"
    PREVIEWING = "previewing"
    PREVIEW_READY = "preview_ready"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


class LoadingStage(StrEnum):
    """Concrete work currently being performed for a loading phase."""

    PROVIDER = "provider"
    DERIVED = "derived"
    SEARCH = "search"
    SWAP = "swap"


@dataclass(frozen=True)
class RefreshTarget:
    """The sole value used by a refresh build to identify its target window."""

    window: str
    days: int
    generation: int = 0


@dataclass(frozen=True)
class LoadingState:
    """Typed, truthful startup/refresh state.

    Candidate counts are counts of discovered files, not guessed percentages
    or ETAs.  ``target`` is captured with the state so a build can be checked
    before it promotes its sidecar.
    """

    phase: LoadingPhase
    target: RefreshTarget
    candidate_count: int = 0
    completed_candidates: int = 0
    error: str | None = None
    stage: LoadingStage | None = None
    # Days of history the published database covers while a staged startup
    # load is still widening toward ``target``; ``0`` when not applicable.
    loaded_days: int = 0


@dataclass(frozen=True)
class CandidateFiles:
    """Explicit files selected for a bounded cold-start preview."""

    claude: tuple[str, ...]
    codex: tuple[str, ...]
    truncated: bool = False

    @property
    def total(self) -> int:
        return len(self.claude) + len(self.codex)


def window_to_days(window: str) -> int:
    """Convert a window token to a positive ``days`` value for ``materialize_views``.

    * ``"1"`` / ``"7"`` / ``"30"`` -> the literal int.
    * ``"month"`` -> days since the first of the current UTC calendar month
      (inclusive of today). On the 1st returns ``1``. UTC matches the
      timezone used by ``materialize_views``' day filter.
    * Anything else -> the ``DEFAULT_WINDOW`` days value (defensive; the
      handler and lifespan both pre-validate input).
    """
    if window in _FIXED_WINDOW_DAYS:
        return _FIXED_WINDOW_DAYS[window]
    if window == "month":
        today = datetime.now(UTC).date()
        return (today - today.replace(day=1)).days + 1
    return _FIXED_WINDOW_DAYS[DEFAULT_WINDOW]


def target_for_window(
    window: str,
    *,
    days: int | None = None,
    generation: int = 0,
) -> RefreshTarget:
    """Build a target, keeping an explicit numeric override displayable.

    Numeric values are deliberately part of the target contract. ``0`` means
    all data, while a positive value is the custom day count supplied by the
    CLI or a refresh control. This keeps the picker, refresh loop, and MCP
    control from silently disagreeing about the database being built.
    """
    if window in VALID_WINDOWS:
        canonical_days = window_to_days(window)
        resolved_days = canonical_days if days is None else max(0, days)
        display_window = (
            window if resolved_days == canonical_days else str(resolved_days)
        )
    elif _CUSTOM_WINDOW_RE.fullmatch(window):
        resolved_days = int(window) if days is None else max(0, days)
        display_window = str(resolved_days)
    else:
        resolved_days = window_to_days(DEFAULT_WINDOW) if days is None else max(0, days)
        display_window = str(resolved_days) if days is not None else DEFAULT_WINDOW
    return RefreshTarget(
        window=display_window,
        days=resolved_days,
        generation=generation,
    )


def next_load_step(loaded_days: int, target_days: int) -> int:
    """Day window the staged startup load builds after ``loaded_days``.

    Startup publishes a widening series of windows (1, 2, 4, 8 ... days) so
    recent history is queryable within seconds instead of after the whole
    target has been read. Doubling keeps the total work of the intermediate
    builds below that of the final one; a step that would land within a
    quarter of the target goes straight to it instead.

    Returns ``target_days`` when there is nothing to widen: an all-data
    target (``0``), or no day-bounded preview to start from (a warm
    snapshot). The target is then the only stage.
    """
    if target_days <= 0 or loaded_days <= 0:
        return target_days
    step = loaded_days * 2
    return target_days if step * 4 >= target_days * 3 else step


def is_valid_refresh_target(value: str) -> bool:
    """Return whether ``value`` is a picker token or a numeric day target."""
    return value in VALID_WINDOWS or _CUSTOM_WINDOW_RE.fullmatch(value) is not None


def make_stdio_refresh_state() -> StdioRefreshState:
    """Create the shared refresh contract for a standalone MCP process."""
    db_path = Path(os.environ.get("INTROSPECT_DB_PATH", str(DEFAULT_DB_PATH)))
    jsonl_glob = os.environ.get("INTROSPECT_JSONL_GLOB", DEFAULT_JSONL_GLOB)
    codex_glob = os.environ.get("INTROSPECT_CODEX_GLOB", DEFAULT_CODEX_GLOB)
    refresh_window = os.environ.get("INTROSPECT_REFRESH_WINDOW", DEFAULT_WINDOW)
    if refresh_window not in VALID_WINDOWS:
        log.warning(
            "Invalid INTROSPECT_REFRESH_WINDOW=%r; falling back to %s",
            refresh_window,
            DEFAULT_WINDOW,
        )
        refresh_window = DEFAULT_WINDOW
    days_env = os.environ.get("INTROSPECT_DAYS")
    days = int(days_env) if days_env is not None else window_to_days(refresh_window)
    target = target_for_window(refresh_window, days=days)
    return StdioRefreshState(
        db_path=db_path,
        jsonl_glob=jsonl_glob,
        codex_glob=codex_glob,
        days=days,
        resolve_projects=os.environ.get("INTROSPECT_RESOLVE_PROJECTS", "1") != "0",
        interval_seconds=float(
            os.environ.get("INTROSPECT_REFRESH_INTERVAL_SECONDS", "600")
        ),
        refresh_target=target,
        refresh_window=target.window,
        refresh_trigger=asyncio.Event(),
        loading_state=LoadingState(LoadingPhase.DISCOVERING, target),
    )


def set_refresh_target(state: RefreshState, window: str) -> RefreshTarget:
    """Atomically publish a new target and advance its generation.

    The compatibility ``refresh_window`` attribute remains mirrored for
    existing templates/callers, but refresh decisions use ``refresh_target``.
    """
    current = getattr(state, "refresh_target", None)
    requested = target_for_window(window)
    changed = True
    if isinstance(current, RefreshTarget) and (
        current.window == requested.window and current.days == requested.days
    ):
        target = current
        changed = False
    else:
        generation = current.generation + 1 if isinstance(current, RefreshTarget) else 1
        target = target_for_window(window, generation=generation)
    state.refresh_target = target
    state.refresh_window = target.window
    state.refresh_pending = bool(getattr(state, "refresh_pending", False)) or changed
    return target


def _partition_date(path: str) -> date | None:
    """Extract a Codex YYYY/MM/DD partition from any path component sequence."""
    parts = Path(path).parts
    for index in range(len(parts) - 2):
        try:
            year, month, day = (int(value) for value in parts[index : index + 3])
            return date(year, month, day)
        except (TypeError, ValueError):
            continue
    return None


def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)  # noqa: PTH204
    except (FileNotFoundError, OSError):
        return 0.0


def _bounded(paths: Iterable[str], limit: int) -> tuple[tuple[str, ...], bool]:
    """Return newest paths first without retaining more than ``limit`` paths."""
    import heapq  # noqa: PLC0415

    iterator: Iterator[str] = iter(paths)
    if limit < 1:
        return (), next(iterator, None) is not None

    selected: list[tuple[float, str]] = []
    truncated = False
    for path in iterator:
        candidate = (_safe_mtime(path), path)
        if len(selected) < limit:
            heapq.heappush(selected, candidate)
        elif candidate > selected[0]:
            heapq.heapreplace(selected, candidate)
            truncated = True
        else:
            truncated = True
    selected.sort(reverse=True)
    return tuple(path for _mtime, path in selected), truncated


def _codex_candidate_paths(
    codex_glob: str, *, moment: datetime, span_days: int
) -> Iterator[str]:
    """Yield Codex files from only the recent YYYY/MM/DD partitions."""
    if "**" not in codex_glob:
        return glob.iglob(codex_glob, recursive=True)  # noqa: PTH207

    def paths():
        seen: set[str] = set()
        for offset in range(span_days):
            partition = (moment - timedelta(days=offset)).date()
            partition_glob = codex_glob.replace(
                "**", f"{partition:%Y}/{partition:%m}/{partition:%d}", 1
            )
            for path in glob.iglob(partition_glob, recursive=True):  # noqa: PTH207
                if path not in seen:
                    seen.add(path)
                    yield path

    return paths()


def discover_cold_start_candidates(
    jsonl_glob: str,
    codex_glob: str | None,
    *,
    days: int = 1,
    now: datetime | None = None,
) -> CandidateFiles:
    """Discover a bounded, conservative file set for the initial preview.

    Claude selection uses a one-day mtime guard band around the requested
    window.  Codex selection prefers its date partitions and falls back to the
    same mtime guard when a test/custom path has no date partition.  The SQL
    timestamp filter remains authoritative after this preselection.
    """
    moment = now or datetime.now(UTC)
    span_days = max(1, days)
    claude_cutoff = (
        moment - timedelta(days=span_days + CLAUDE_MTIME_GUARD_DAYS)
    ).timestamp()
    claude = (
        path
        for path in glob.iglob(jsonl_glob, recursive=True)  # noqa: PTH207
        if _safe_mtime(path) >= claude_cutoff
    )

    codex: Iterable[str] = ()
    if codex_glob is not None:
        fallback_cutoff = (
            moment - timedelta(days=span_days + CLAUDE_MTIME_GUARD_DAYS)
        ).timestamp()
        codex = (
            path
            for path in _codex_candidate_paths(
                codex_glob, moment=moment, span_days=span_days
            )
            if (
                _partition_date(path) is not None
                or _safe_mtime(path) >= fallback_cutoff
            )
        )
        # Date-partitioned Codex files are selected by partition, while
        # unpartitioned custom paths retain the conservative mtime fallback.
        codex = (
            path
            for path in codex
            if (
                (partition := _partition_date(path)) is None
                or partition >= (moment - timedelta(days=span_days - 1)).date()
            )
        )

    claude_selected, claude_truncated = _bounded(claude, MAX_COLD_START_CANDIDATES)
    remaining = max(0, MAX_COLD_START_CANDIDATES - len(claude_selected))
    codex_selected, codex_truncated = _bounded(codex, remaining)
    return CandidateFiles(
        claude_selected,
        codex_selected,
        claude_truncated or codex_truncated,
    )


class RefreshState(Protocol):
    """Contract between :func:`refresh_loop` (writer) and :func:`wait_for_refresh`
    (reader). FastAPI's ``app.state`` satisfies this after :mod:`api.main` sets
    the attributes during startup.
    """

    refresh_trigger: asyncio.Event | None
    refresh_in_progress: bool
    refresh_started_at: datetime | None
    last_refreshed_at: datetime | None
    refresh_window: str
    last_built_days: int
    refresh_target: RefreshTarget
    refresh_pending: bool
    loading_state: LoadingState
    db_path: Path


@dataclass
class StdioRefreshState:
    """Mutable lifecycle state owned by a standalone stdio MCP server."""

    db_path: Path
    jsonl_glob: str
    codex_glob: str
    days: int
    resolve_projects: bool
    interval_seconds: float
    refresh_target: RefreshTarget
    refresh_window: str
    refresh_trigger: asyncio.Event | None
    refresh_in_progress: bool = False
    refresh_started_at: datetime | None = None
    last_refreshed_at: datetime | None = None
    last_built_days: int = 0
    refresh_pending: bool = False
    loading_state: LoadingState = field(
        default_factory=lambda: LoadingState(
            LoadingPhase.DISCOVERING, RefreshTarget(DEFAULT_WINDOW, 30)
        )
    )
    database_ready: bool = False
    database_snapshot: bool = False
    database_label: str = "preview"


class RefreshOutcome(Enum):
    """Result classes for :func:`wait_for_refresh`."""

    DISABLED = "disabled"  # No trigger configured (auto-refresh off).
    UNCHANGED = "unchanged"  # Loop woke but JSONL files were unchanged.
    COMPLETED = "completed"  # Rebuild finished within the wait budget.
    STILL_RUNNING = "still_running"  # Started but did not finish in time.


@dataclass(frozen=True)
class RefreshResult:
    outcome: RefreshOutcome
    last_refreshed_at: datetime | None
    loading_state: LoadingState | None = None


# Internal poll cadence — kept private because callers tune *budgets*, not
# step granularity. Two phases: a brief one to detect that the loop picked up
# the trigger, then a longer one to wait for completion.
_START_TIMEOUT = 0.5
_START_STEP = 0.05
_FINISH_STEP = 0.1


async def wait_for_refresh(
    state: RefreshState,
    *,
    finish_timeout: float = 3.0,
) -> RefreshResult:
    """Set the refresh trigger and wait until the background loop finishes.

    Returns one of four outcomes based on what the loop did:

    * ``DISABLED`` — no trigger on ``state`` (auto-refresh is off).
    * ``UNCHANGED`` — loop woke but JSONL mtimes were unchanged; no rebuild ran.
    * ``COMPLETED`` — rebuild finished within ``finish_timeout``.
    * ``STILL_RUNNING`` — rebuild started but did not finish in time.
    """

    def result(outcome: RefreshOutcome, timestamp: datetime | None) -> RefreshResult:
        loading_state = getattr(state, "loading_state", None)
        return RefreshResult(outcome, timestamp, loading_state)

    if state.refresh_trigger is None:
        return result(RefreshOutcome.DISABLED, state.last_refreshed_at)

    last_before = state.last_refreshed_at
    state.refresh_trigger.set()

    waited = 0.0
    while waited < _START_TIMEOUT:
        if state.refresh_in_progress:
            break
        await asyncio.sleep(_START_STEP)
        waited += _START_STEP

    if state.refresh_in_progress:
        waited = 0.0
        while waited < finish_timeout:
            if not state.refresh_in_progress:
                break
            await asyncio.sleep(_FINISH_STEP)
            waited += _FINISH_STEP

    last_after = state.last_refreshed_at
    if last_after != last_before and last_after is not None:
        return result(RefreshOutcome.COMPLETED, last_after)
    if state.refresh_in_progress:
        return result(RefreshOutcome.STILL_RUNNING, last_after)
    return result(RefreshOutcome.UNCHANGED, last_after)


def newest_mtime(jsonl_glob: str, codex_glob: str | None = None) -> float:
    """Return the newest mtime among files matching ``jsonl_glob`` (and,
    when given, ``codex_glob``), so the caller can watch both trees.

    Returns ``0.0`` if nothing matches. Defensively skips files that disappear
    between ``glob`` and ``os.path.getmtime``.
    """
    paths = glob.glob(jsonl_glob, recursive=True)  # noqa: PTH207
    if codex_glob is not None:
        paths += glob.glob(codex_glob, recursive=True)  # noqa: PTH207
    latest = 0.0
    for p in paths:
        try:
            mtime = os.path.getmtime(p)  # noqa: PTH204
        except FileNotFoundError:
            continue
        latest = max(latest, mtime)
    return latest


def _rebuild_sidecar(  # noqa: PLR0913
    sidecar: Path,
    jsonl_glob: str,
    days: int,
    resolve_projects: bool,
    codex_glob: str | None = None,
    *,
    jsonl_candidates: list[str] | None = None,
    codex_candidates: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    stage: Callable[[LoadingStage], None] | None = None,
    search_index: bool = True,
) -> None:
    """Rebuild the materialized DB into a fresh sidecar file.

    ``search_index=False`` leaves out the BM25 index — the slowest part of a
    build — for startup stages that are about to be superseded anyway.
    """
    with contextlib.suppress(FileNotFoundError):
        sidecar.unlink()
    conn = duckdb.connect(str(sidecar))
    try:
        materialize_views(
            conn,
            jsonl_glob,
            days,
            resolve_projects=resolve_projects,
            codex_glob=codex_glob,
            jsonl_candidates=jsonl_candidates,
            codex_candidates=codex_candidates,
            progress=progress,
            phase=(
                (lambda name: stage(LoadingStage(name))) if stage is not None else None
            ),
        )
        if stage is not None:
            stage(LoadingStage.SEARCH)
        build_search_corpus(conn, index=search_index)
    finally:
        conn.close()


def _index_sidecar(db_path: Path, sidecar: Path) -> None:
    """Copy the published DB into ``sidecar`` and add the search index there.

    The published file is only ever opened read-only, so copying it while
    requests are being served is safe; the caller swaps the result in.
    """
    shutil.copyfile(db_path, sidecar)
    conn = duckdb.connect(str(sidecar))
    try:
        build_search_index(conn)
    finally:
        conn.close()


async def _await_sidecar_writer(task: asyncio.Task[None]) -> None:
    """Drain non-cancellable filesystem work before lifecycle cleanup runs."""
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        with contextlib.suppress(BaseException):
            await task
        raise


async def run_stdio_refresh(state: StdioRefreshState) -> None:
    """Publish a preview, then reuse the normal refresh loop for authority.

    This task starts only after FastMCP has entered its lifespan, allowing the
    initialize and tools/list requests to complete without waiting for JSONL
    discovery or materialization.  Reads remain unavailable until the preview
    or a compatible warm snapshot has been published.
    """
    # Only a persistent consumer can accept manual refresh requests. The
    # one-shot startup build keeps its event private, including while loading.
    state.refresh_trigger = asyncio.Event() if state.interval_seconds > 0 else None
    try:
        await _load_stdio_data(state)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        state.refresh_pending = True
        _set_loading(
            cast(RefreshState, state),
            LoadingPhase.FAILED,
            state.refresh_target,
            error=f"startup data loading failed: {exc}",
        )
        log.warning("stdio startup data loading failed", exc_info=True)
    finally:
        state.refresh_trigger = None


async def _load_stdio_data(state: StdioRefreshState) -> None:
    sidecar = state.db_path.with_name(state.db_path.name + ".next")
    warm_snapshot = await asyncio.to_thread(
        has_compatible_materialized_db, state.db_path
    )
    await asyncio.to_thread(state.db_path.parent.mkdir, parents=True, exist_ok=True)
    if warm_snapshot:
        state.database_ready = True
        state.database_snapshot = True
        state.database_label = "warm snapshot"
        state.last_refreshed_at = datetime.now(UTC)
        state.loading_state = LoadingState(
            LoadingPhase.PREVIEW_READY,
            state.refresh_target,
            stage=LoadingStage.SEARCH,
        )
    else:
        preview_days = 0 if state.days == 0 else 1
        candidates = await asyncio.to_thread(
            discover_cold_start_candidates,
            state.jsonl_glob,
            state.codex_glob,
            days=max(1, preview_days),
        )
        state.loading_state = LoadingState(
            LoadingPhase.PREVIEWING,
            state.refresh_target,
            stage=LoadingStage.PROVIDER,
            candidate_count=candidates.total,
        )

        def progress(completed: int, total: int) -> None:
            state.loading_state = LoadingState(
                LoadingPhase.PREVIEWING,
                state.refresh_target,
                stage=LoadingStage.PROVIDER,
                candidate_count=total,
                completed_candidates=completed,
            )

        build_task = asyncio.create_task(
            asyncio.to_thread(
                _rebuild_sidecar,
                sidecar,
                state.jsonl_glob,
                preview_days,
                state.resolve_projects,
                state.codex_glob,
                jsonl_candidates=list(candidates.claude) if state.days else None,
                codex_candidates=list(candidates.codex) if state.days else None,
                progress=progress,
                # A day-bounded preview is replaced within seconds by the
                # staged load, which adds the index at the end.
                search_index=state.days == 0,
            )
        )
        await _await_sidecar_writer(build_task)
        await _await_sidecar_writer(
            asyncio.create_task(asyncio.to_thread(_swap_in, state.db_path, sidecar))
        )

        state.database_ready = True
        unlimited = state.days == 0
        state.database_label = "authoritative" if unlimited else "preview"
        state.last_built_days = preview_days
        state.last_refreshed_at = datetime.now(UTC)
        state.loading_state = LoadingState(
            LoadingPhase.READY if unlimited else LoadingPhase.PREVIEW_READY,
            state.refresh_target,
            stage=LoadingStage.SEARCH,
            candidate_count=0 if unlimited else candidates.total,
            completed_candidates=0 if unlimited else candidates.total,
            loaded_days=preview_days,
        )

    state.refresh_pending = state.days > 0 or warm_snapshot
    if state.refresh_pending or state.interval_seconds > 0:
        trigger = state.refresh_trigger or asyncio.Event()
        app = SimpleNamespace(state=state)
        await refresh_loop(
            cast("FastAPI", app),
            state.db_path,
            state.jsonl_glob,
            state.days,
            state.resolve_projects,
            state.interval_seconds,
            trigger=trigger,
            codex_glob=state.codex_glob,
            initial=state.refresh_pending,
            one_shot=state.interval_seconds <= 0,
        )


def _swap_in(db_path: Path, sidecar: Path) -> None:
    """Atomically rename ``sidecar`` over ``db_path``.

    Per-request connections are opened directly from ``db_path`` in the
    middleware, so this is now just an atomic file swap. In-flight cursors
    keep reading from the old inode (which lingers until they close), and
    new connections after the swap see the fresh data.
    """
    os.replace(str(sidecar), str(db_path))  # noqa: PTH105


def _compute_days(state: RefreshState, default: int) -> int:
    """Resolve the days-window value from ``state.refresh_window``.

    Falls back to ``default`` only when the state attribute is missing
    entirely. An invalid token is delegated to :func:`window_to_days`, which
    returns the ``DEFAULT_WINDOW`` days value — matching the lifespan's
    invalid-env fallback so the two code paths agree.
    """
    target = getattr(state, "refresh_target", None)
    if isinstance(target, RefreshTarget):
        return target.days
    window = getattr(state, "refresh_window", None)
    if not isinstance(window, str):
        return default
    if is_valid_refresh_target(window) and window not in VALID_WINDOWS:
        return int(window)
    return window_to_days(window)


def _window_changed(state: RefreshState, current_days: int) -> bool:
    """Has the window changed since the last successful rebuild?

    Used by :func:`refresh_loop` to force a rebuild when the user picks a new
    window even though JSONL mtimes are unchanged.
    """
    last = getattr(state, "last_built_days", None)
    return last != current_days


def _stage_days(state: RefreshState, target_days: int, *, staged: bool) -> int | None:
    """Window of the next staged build, or ``None`` for a regular indexed one."""
    if not staged:
        return None
    return next_load_step(getattr(state, "last_built_days", 0), target_days)


def _rebuild_wanted(state: RefreshState, current_days: int) -> bool:
    """Does an unchanged filesystem still need a build?

    Yes when the picker chose a new window, or a build is owed: the startup
    load, a staged load still widening, or a retry after a failure.
    """
    pending = bool(getattr(state, "refresh_pending", False))
    return pending or _window_changed(state, current_days)


def _current_target(state: RefreshState, default_days: int) -> RefreshTarget:
    target = getattr(state, "refresh_target", None)
    if isinstance(target, RefreshTarget):
        return target
    window = getattr(state, "refresh_window", DEFAULT_WINDOW)
    return target_for_window(window, days=_compute_days(state, default_days))


def _set_loading(  # noqa: PLR0913
    state: RefreshState,
    phase: LoadingPhase,
    target: RefreshTarget,
    *,
    stage: LoadingStage | None = None,
    candidate_count: int = 0,
    completed_candidates: int = 0,
    error: str | None = None,
    loaded_days: int = 0,
) -> None:
    state.loading_state = LoadingState(
        phase,
        target,
        stage=stage,
        candidate_count=candidate_count,
        completed_candidates=completed_candidates,
        error=error,
        loaded_days=loaded_days,
    )


def _loaded_days(state: RefreshState) -> int:
    previous = getattr(state, "loading_state", None)
    return previous.loaded_days if isinstance(previous, LoadingState) else 0


def _start_refresh(state: RefreshState, target: RefreshTarget) -> None:
    state.refresh_started_at = datetime.now(UTC)
    state.refresh_in_progress = True
    _set_loading(
        state,
        LoadingPhase.LOADING,
        target,
        stage=LoadingStage.PROVIDER,
        loaded_days=_loaded_days(state),
    )


def _finish_refresh(state: RefreshState) -> None:
    state.refresh_in_progress = False
    state.refresh_started_at = None


def _report_progress(
    state: RefreshState,
    default_days: int,
    build_target: RefreshTarget,
    completed: int,
    total: int,
) -> None:
    """Publish provider progress while ignoring obsolete build callbacks."""
    if _current_target(state, default_days) != build_target:
        return
    _set_loading(
        state,
        LoadingPhase.LOADING,
        build_target,
        stage=LoadingStage.PROVIDER,
        candidate_count=total,
        completed_candidates=completed,
        loaded_days=_loaded_days(state),
    )


def _report_stage(
    state: RefreshState,
    default_days: int,
    build_target: RefreshTarget,
    current_stage: LoadingStage,
) -> None:
    """Publish build-stage progress while ignoring obsolete build callbacks."""
    if _current_target(state, default_days) != build_target:
        return
    previous = getattr(state, "loading_state", None)
    _set_loading(
        state,
        LoadingPhase.LOADING,
        build_target,
        stage=current_stage,
        candidate_count=(
            previous.candidate_count if isinstance(previous, LoadingState) else 0
        ),
        completed_candidates=(
            previous.completed_candidates if isinstance(previous, LoadingState) else 0
        ),
        loaded_days=_loaded_days(state),
    )


async def _build_once(  # noqa: PLR0913
    app: FastAPI,
    db_path: Path,
    sidecar: Path,
    jsonl_glob: str,
    target: RefreshTarget,
    resolve_projects: bool,
    codex_glob: str | None,
    default_days: int,
    *,
    stage_days: int | None = None,
) -> bool:
    """Build and promote one target, returning whether it was promoted.

    ``stage_days`` marks a build that belongs to the staged startup load: it
    covers that many days (possibly fewer than the target) and skips the
    search index. A stage short of the target is published as a preview and
    leaves the refresh in progress, so the indicator keeps polling until the
    next stage starts.
    """
    state = app.state
    build_days = target.days if stage_days is None else stage_days
    complete = build_days == target.days
    _start_refresh(state, target)

    def report_progress(completed: int, total: int) -> None:
        _report_progress(state, default_days, target, completed, total)

    def report_stage(current_stage: LoadingStage) -> None:
        _report_stage(state, default_days, target, current_stage)

    build_task = asyncio.create_task(
        asyncio.to_thread(
            _rebuild_sidecar,
            sidecar,
            jsonl_glob,
            build_days,
            resolve_projects,
            codex_glob,
            progress=report_progress,
            stage=report_stage,
            search_index=stage_days is None,
        )
    )
    try:
        await _await_sidecar_writer(build_task)

        # A picker change while the sidecar was being built makes it stale.
        # Never publish a result for an obsolete generation.
        current_target = _current_target(state, default_days)
        if current_target != target:
            with contextlib.suppress(FileNotFoundError):
                sidecar.unlink()
            _set_loading(state, LoadingPhase.DISCOVERING, current_target)
            _finish_refresh(state)
            return False

        report_stage(LoadingStage.SWAP)
        await _await_sidecar_writer(
            asyncio.create_task(asyncio.to_thread(_swap_in, db_path, sidecar))
        )
        state.database_snapshot = False
        state.database_label = "authoritative" if complete else "preview"
        # Record the post-swap window first so a freak exception on the
        # timestamp assignment can't leave state thinking the DB still holds
        # the previous window's data and force a needless rebuild on the next
        # tick.
        state.last_built_days = build_days
        state.last_refreshed_at = datetime.now(UTC)
        if complete:
            state.refresh_pending = False
            _set_loading(state, LoadingPhase.READY, target)
        else:
            _set_loading(
                state,
                LoadingPhase.PREVIEW_READY,
                target,
                stage=LoadingStage.PROVIDER,
                loaded_days=build_days,
            )
    except BaseException:
        _finish_refresh(state)
        raise
    else:
        if complete:
            _finish_refresh(state)
        return True


async def _publish_search_index(db_path: Path, sidecar: Path) -> None:
    """Add the search index to the published DB once a staged load is done.

    Best effort: on failure search simply stays on ILIKE until the next
    regular rebuild, which always builds the index.
    """
    try:
        await _await_sidecar_writer(
            asyncio.create_task(asyncio.to_thread(_index_sidecar, db_path, sidecar))
        )
        await _await_sidecar_writer(
            asyncio.create_task(asyncio.to_thread(_swap_in, db_path, sidecar))
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        log.warning("search index build failed; search stays on ILIKE", exc_info=True)


async def _finish_staged_load(db_path: Path, sidecar: Path, *, staged: bool) -> bool:
    """Add the index a staged load left out; returns the new ``staged`` flag."""
    if staged:
        await _publish_search_index(db_path, sidecar)
    return False


def _record_refresh_failure(state: RefreshState, default_days: int) -> None:
    """Publish a failed build; the previous snapshot stays live."""
    _finish_refresh(state)
    _set_loading(
        state,
        LoadingPhase.FAILED,
        _current_target(state, default_days),
        error="refresh failed; retrying",
        loaded_days=_loaded_days(state),
    )
    state.refresh_pending = True
    log.warning("refresh failed; will retry next tick", exc_info=True)


async def refresh_loop(  # noqa: PLR0913
    app: FastAPI,
    db_path: Path,
    jsonl_glob: str,
    days: int,
    resolve_projects: bool,
    interval_seconds: float,
    trigger: asyncio.Event,
    codex_glob: str | None = None,
    *,
    initial: bool = False,
    one_shot: bool = False,
) -> None:
    """Poll JSONL mtime and rebuild the materialized DB when files change.

    The loop sleeps up to ``interval_seconds`` between ticks, but wakes early
    when ``trigger`` is set (e.g. a manual "Refresh now" click). The mtime
    short-circuit still gates the rebuild — a manual wake on an unchanged
    filesystem is a fast no-op unless the user picked a new window.

    The ``days`` parameter is the initial default; each rebuild re-reads
    ``app.state.refresh_window`` so the picker's choice is honoured by both
    manual refreshes and idle ticks.

    ``codex_glob``, when given, is watched alongside ``jsonl_glob`` so new
    Codex sessions trigger a rebuild too.

    ``initial`` runs the staged startup load before the first wait: widening
    day windows (see :func:`next_load_step`) are published one after another
    without the search index, and the index is added once the target window
    is in place. Every later rebuild is a single build with the index.
    """
    sidecar = db_path.with_name(db_path.name + ".next")
    last_mtime = await asyncio.to_thread(newest_mtime, jsonl_glob, codex_glob)
    skip_wait = initial
    # Staged until the target window is published. A warm snapshot has no
    # day-bounded preview to widen, so its only stage is the target itself:
    # still index-free, because fresh data sooner beats ranked search sooner.
    staged = initial
    try:
        while True:
            try:
                if skip_wait:
                    skip_wait = False
                else:
                    if one_shot:
                        return
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(trigger.wait(), timeout=interval_seconds)
                    trigger.clear()
                current = await asyncio.to_thread(newest_mtime, jsonl_glob, codex_glob)
                target = _current_target(app.state, days)
                current_days = target.days
                if current <= last_mtime and not _rebuild_wanted(
                    app.state, current_days
                ):
                    # The handler may have optimistically flipped these true on
                    # POST so the polling fragment always starts. Clear them on
                    # a no-op tick so the indicator doesn't poll forever.
                    # last_refreshed_at intentionally stays put — nothing was
                    # refreshed, so the UI honestly reverts to the prior value.
                    _finish_refresh(app.state)
                    continue
                stage_days = _stage_days(app.state, current_days, staged=staged)
                log.info(
                    "rebuilding materialized DB (days=%s)",
                    current_days if stage_days is None else stage_days,
                )
                promoted = await _build_once(
                    app,
                    db_path,
                    sidecar,
                    jsonl_glob,
                    target,
                    resolve_projects,
                    codex_glob,
                    days,
                    stage_days=stage_days,
                )
                if not promoted:
                    skip_wait = one_shot
                    continue
                if staged and stage_days != current_days:
                    # More history to go: build the next stage right away.
                    skip_wait = True
                    continue
                staged = await _finish_staged_load(db_path, sidecar, staged=staged)
                if one_shot:
                    return
                last_mtime = current
                log.info("refresh complete")
            except asyncio.CancelledError:
                raise
            except Exception:
                _record_refresh_failure(app.state, days)
                if one_shot:
                    return
                continue
    finally:
        _finish_refresh(app.state)
        with contextlib.suppress(FileNotFoundError):
            sidecar.unlink()
