"""Unit tests for the web_search tool with mocked external API calls."""

import json
from unittest.mock import patch

import pytest

from tools._utils import HttpRequestError
from tools.web_search import web_search


def test_web_search_success_default_max_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "secret-tavily-key")
    mock_payload = {
        "results": [
            {
                "title": "Example article",
                "url": "https://example.com/article",
                "content": "A short description of the article.",
            }
        ]
    }

    with patch("tools.web_search.request_json", return_value=mock_payload) as mock_req:
        res = web_search(query="Latest developments in AI agents")

    assert res == {
        "ok": True,
        "query": "Latest developments in AI agents",
        "results": [
            {
                "title": "Example article",
                "url": "https://example.com/article",
                "snippet": "A short description of the article.",
            }
        ],
        "total_results": 1,
    }
    assert mock_req.call_args.kwargs["json_body"] == {
        "query": "Latest developments in AI agents",
        "max_results": 5,
    }
    json.dumps(res, allow_nan=False)


def test_web_search_empty_results_and_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "secret-tavily-key")

    with patch("tools.web_search.request_json", return_value={"results": []}):
        empty_res = web_search(query="obscure query", max_results=1)
    assert empty_res == {
        "ok": True,
        "query": "obscure query",
        "results": [],
        "total_results": 0,
    }

    many = [
        {"title": f"Title {i}", "url": f"https://example.com/{i}", "content": f"Snippet {i}"}
        for i in range(15)
    ]
    with patch("tools.web_search.request_json", return_value={"results": many}):
        capped_res = web_search(query="AI agents", max_results=10)
    assert capped_res["ok"] is True
    assert capped_res["total_results"] == 10
    assert len(capped_res["results"]) == 10


@pytest.mark.parametrize("query", [None, "", "   ", 123, ["ai"]])
def test_web_search_invalid_or_missing_query(query: object) -> None:
    res = web_search(query=query)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_QUERY"
    json.dumps(res, allow_nan=False)


@pytest.mark.parametrize("max_results", [0, -1, 11, 5.5, "5", True, None])
def test_web_search_invalid_max_results(max_results: object) -> None:
    res = web_search(query="AI agents", max_results=max_results)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_MAX_RESULTS"


def test_web_search_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    res = web_search(query="AI agents")
    assert res["ok"] is False
    assert res["error"]["code"] == "SEARCH_SERVICE_UNAVAILABLE"


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (HttpRequestError(kind="network", message="timeout"), "SEARCH_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=502, message="502"), "SEARCH_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=429, message="429"), "SEARCH_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=401, message="401"), "SEARCH_API_ERROR"),
        (HttpRequestError(kind="http", status_code=400, message="400"), "SEARCH_API_ERROR"),
        (HttpRequestError(kind="invalid_json", message="bad json"), "SEARCH_API_ERROR"),
    ],
)
def test_web_search_api_failures_never_expose_key(
    monkeypatch: pytest.MonkeyPatch, exc: HttpRequestError, expected_code: str
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "secret-tavily-key")

    with patch("tools.web_search.request_json", side_effect=exc):
        res = web_search(query="AI agents")

    assert res["ok"] is False
    assert res["error"]["code"] == expected_code
    assert "secret-tavily-key" not in json.dumps(res)


def test_web_search_malformed_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "secret-tavily-key")

    with patch("tools.web_search.request_json", return_value={"results": "not-a-list"}):
        res = web_search(query="AI agents")

    assert res["ok"] is False
    assert res["error"]["code"] == "SEARCH_API_ERROR"
