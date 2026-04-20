from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.config.models import AppConfig
from jarvis.tools.base import ToolRuntime
from jarvis.tools.web import (
    WebFollowLinksTool,
    WebOpenTool,
    _extract_duckduckgo_results,
    _validate_public_web_url,
)


def make_runtime(tmp_path: Path) -> ToolRuntime:
    return ToolRuntime(
        cwd=tmp_path,
        config=AppConfig(history_dir=tmp_path / "history", allowed_directories=[tmp_path]),
    )


def test_validate_public_web_url_blocks_private_hosts() -> None:
    with pytest.raises(ValueError):
        _validate_public_web_url("http://localhost:8080", resolve_dns=False)
    with pytest.raises(ValueError):
        _validate_public_web_url("http://127.0.0.1", resolve_dns=False)
    with pytest.raises(ValueError):
        _validate_public_web_url("http://192.168.1.10", resolve_dns=False)
    with pytest.raises(ValueError):
        _validate_public_web_url("file:///etc/passwd", resolve_dns=False)


def test_validate_public_web_url_accepts_wrapped_multiline_link() -> None:
    wrapped = "https://example.com/this/is/a/\nvery/long/path?topic=ai"
    assert _validate_public_web_url(wrapped, resolve_dns=False) == "https://example.com/this/is/a/very/long/path?topic=ai"


def test_extract_duckduckgo_results_parses_redirect_links() -> None:
    html = """
<html>
  <body>
    <a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freuters.com%2Ftechnology%2F">Reuters Tech</a>
    <a href="/l/?uddg=https%3A%2F%2Fexample.com%2Fguide">Example Guide</a>
    <a href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F">Python Docs</a>
    <a href="https://example.com/guide">Duplicate</a>
    <a href="/about">DuckDuckGo About</a>
  </body>
</html>
"""
    results = _extract_duckduckgo_results(html, max_results=5)
    assert [item["url"] for item in results] == [
        "https://reuters.com/technology/",
        "https://example.com/guide",
        "https://docs.python.org/3/",
    ]
    assert results[0]["title"] == "Reuters Tech"


def test_web_open_tool_uses_parsed_page_payload(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    monkeypatch.setattr("jarvis.tools.web._http_client", lambda **_: _DummyClient())
    monkeypatch.setattr(
        "jarvis.tools.web._fetch_page",
        lambda *_args, **_kwargs: {
            "url": "https://example.com/article",
            "title": "Demo Article",
            "content_type": "text/html",
            "text": "Texto principal de prueba",
            "excerpt": "Texto principal",
            "links": [{"url": "https://example.com/next", "text": "Siguiente"}],
        },
    )

    result = WebOpenTool().run({"url": "https://example.com/article"}, make_runtime(tmp_path))

    assert result.success is True
    assert result.data["title"] == "Demo Article"
    assert result.data["links"][0]["url"] == "https://example.com/next"


def test_web_follow_links_tool_prioritizes_relevant_links(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    pages = {
        "https://example.com/start": {
            "url": "https://example.com/start",
            "title": "Home",
            "content_type": "text/html",
            "text": "Página inicial",
            "excerpt": "Página inicial",
            "links": [
                {"url": "https://example.com/python-textual", "text": "Python Textual tutorial"},
                {"url": "https://example.com/random", "text": "Random stuff"},
            ],
        },
        "https://example.com/python-textual": {
            "url": "https://example.com/python-textual",
            "title": "Python Textual Guide",
            "content_type": "text/html",
            "text": "Contenido relevante de textual",
            "excerpt": "Contenido relevante",
            "links": [],
        },
        "https://example.com/random": {
            "url": "https://example.com/random",
            "title": "Random",
            "content_type": "text/html",
            "text": "Contenido no relevante",
            "excerpt": "Contenido no relevante",
            "links": [],
        },
    }

    class _DummyClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    monkeypatch.setattr("jarvis.tools.web._http_client", lambda **_: _DummyClient())
    monkeypatch.setattr("jarvis.tools.web._fetch_page", lambda _client, url, **_kwargs: pages[url])

    result = WebFollowLinksTool().run(
        {
            "seed_urls": ["https://example.com/start"],
            "query": "python textual",
            "max_pages": 2,
            "depth": 1,
        },
        make_runtime(tmp_path),
    )

    assert result.success is True
    assert result.data["pages_visited"] == 2
    assert [page["url"] for page in result.data["visited_pages"]] == [
        "https://example.com/start",
        "https://example.com/python-textual",
    ]
