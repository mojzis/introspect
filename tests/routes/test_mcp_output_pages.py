"""MCP output pages: per-session list + detail pane, and the tools overview."""

import re
import tempfile
from pathlib import Path

from ..conftest import MO_SID, MO_SID2, write_mcp_output_session
from .conftest import _patched_client


def _client(tmp: str):
    write_mcp_output_session(Path(tmp))
    return _patched_client(Path(tmp))


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_mcp_output_lists_session_and_selects_it():
    """6 MCP calls (1 error), 724 chars, median 70 (all servers), max 500."""
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/mcp-output")
        assert response.status_code == 200
        text = _text(response.text)
        assert "6 (1) 724 70 500" in text
        assert f"/mcp-output/sessions/{MO_SID}" in response.text
        assert "By MCP server" in text  # first session's pane is pre-selected


def test_mcp_output_session_pane():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get(
            f"/mcp-output/sessions/{MO_SID}", headers={"HX-Request": "true"}
        )
        assert response.status_code == 200
        text = _text(response.text)
        assert "linear 5 674 4 85 169 500" in text
        assert "+1 img" in text
        assert "?focus=o2" in response.text
        assert "Bash" not in text
        assert "<nav" not in response.text


def test_mcp_output_session_pane_unknown_session_is_404():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/mcp-output/sessions/nope")
        assert response.status_code == 404


def test_mcp_output_sort_by_total_and_by_largest_result():
    """MO_SID has the larger total (724 vs 640), MO_SID2 the larger max."""
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        by_total = client.get("/mcp-output?sort=chars").text
        by_max = client.get("/mcp-output?sort=max").text
        assert by_total.index(MO_SID) < by_total.index(MO_SID2)
        assert by_max.index(MO_SID2) < by_max.index(MO_SID)


def test_mcp_output_bad_sort_falls_back_to_chars():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/mcp-output?sort=drop&page=9")
        assert response.status_code == 200
        assert "Page 1 of 1" in response.text
        assert 'tool-btn-active">chars' in response.text


def test_mcp_output_tools_overview():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/mcp-output/tools")
        assert response.status_code == 200
        text = _text(response.text)
        assert "linear 4 1 5 674 4 85 169 500 1" in text
        assert "chrome 1 1 1 50 50 50 50 50" in text
        largest = text.split("Largest results")[1]
        assert largest.index("list_issues") < largest.index("get_issue")


def test_mcp_output_tools_filter_by_server():
    with tempfile.TemporaryDirectory() as tmp, _client(tmp) as client:
        response = client.get("/mcp-output/tools?server=chrome")
        assert response.status_code == 200
        per_tool = response.text.split("Per tool")[1].split("Largest results")[0]
        assert "&mdash; chrome" in per_tool
        assert "screenshot" in per_tool
        assert "get_issue" not in per_tool
