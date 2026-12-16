"""ToolSearch pages: per-session list + detail pane, and the tools overview."""

import re
import tempfile
from pathlib import Path

from ..conftest import TS_SID, write_tool_search_session
from .conftest import _patched_client


def _client(tmp: str):
    write_tool_search_session(Path(tmp))
    return _patched_client(Path(tmp))


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_tool_search_lists_session_and_selects_it():
    """Main thread 800+2000+1000(est, 400+600) + subagent 300 = 4100 tokens."""
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/tool-search")
        assert response.status_code == 200
        text = _text(response.text)
        assert "4,100" in text
        assert f"/tool-search/sessions/{TS_SID}" in response.text
        assert "By MCP server" in text  # first session's pane is pre-selected


def test_tool_search_session_pane():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get(
            f"/tool-search/sessions/{TS_SID}", headers={"HX-Request": "true"}
        )
        assert response.status_code == 200
        text = _text(response.text)
        assert "list_comments" in text
        assert "zzz nothing" in text
        assert "1 unsized" in text
        assert "<nav" not in response.text


def test_tool_search_session_pane_unknown_session_is_404():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/tool-search/sessions/nope")
        assert response.status_code == 404


def test_tool_search_bad_sort_falls_back_to_tokens():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/tool-search?sort=drop&page=9")
        assert response.status_code == 200
        assert "Page 1 of 1" in response.text


def test_tool_search_tools_overview():
    """linear: 800 + 800 + 1200 + 400 + 600 = 3800 tokens over 6 loads."""
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/tool-search/tools")
        assert response.status_code == 200
        text = _text(response.text)
        assert "linear 3 6 1 3,800" in text
        assert "derived" in text
        assert "zzz nothing" in text


def test_tool_search_tools_filter_by_server():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/tool-search/tools?server=built-in")
        assert response.status_code == 200
        per_tool = response.text.split("Per tool")[1].split("Keyword searches")[0]
        assert "&mdash; built-in" in per_tool
        assert "Monitor" in per_tool
        assert "get_issue" not in per_tool
