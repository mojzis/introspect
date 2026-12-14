"""Embedded MCP reports truthful startup state for each kind of target."""

import asyncio
from unittest.mock import patch

from introspect.api.main import app
from introspect.db import connect_read_hardened
from introspect.mcp.tools import recent_sessions, search_conversations
from introspect.refresh import LoadingPhase
from introspect.search import fts_ready

from .conftest import _patched_client


def test_unlimited_embedded_results_are_authoritative(tmp_path):
    with _patched_client(
        tmp_path,
        extra_env={"INTROSPECT_DAYS": "0", "INTROSPECT_REFRESH_INTERVAL_SECONDS": "0"},
    ):
        result = recent_sessions()
        assert "Partial data" not in result
        assert app.state.loading_state.phase is LoadingPhase.READY
        assert app.state.database_label == "authoritative"
        assert app.state.loading_state.candidate_count == 0


def test_day_bounded_preview_is_served_without_the_search_index(tmp_path):
    """A windowed start publishes the first day at once and says so."""

    async def idle_refresh_loop(*args, **kwargs) -> None:
        # Hold the staged load so the preview stays observable.
        await asyncio.Event().wait()

    with (
        patch("introspect.api.main.refresh_loop", idle_refresh_loop),
        _patched_client(tmp_path, extra_env={"INTROSPECT_DAYS": "10"}),
    ):
        result = recent_sessions()
        assert "covers the most recent 1 day(s) so far" in result
        assert "loaded_days=1" in result
        assert app.state.loading_state.phase is LoadingPhase.PREVIEW_READY
        with connect_read_hardened(app.state.db_path) as conn:
            assert fts_ready(conn) is False
        assert "Partial data" in search_conversations("anything")
