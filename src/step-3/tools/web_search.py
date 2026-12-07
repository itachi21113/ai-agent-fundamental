"""Web search tool backed by the Tavily Search API."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

from ._utils import HttpRequestError, error_response, request_json

load_dotenv()

_TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_DEFAULT_MAX_RESULTS = 5
_MIN_RESULTS = 1
_MAX_RESULTS_LIMIT = 10
_REQUEST_TIMEOUT_SECONDS = 15.0


def _map_http_error(exc: HttpRequestError) -> dict[str, Any]:
    if exc.kind in {"network", "timeout"}:
        return error_response(
            "SEARCH_SERVICE_UNAVAILABLE",
            "Search service is currently unavailable.",
        )

    if exc.kind == "http":
        if exc.status_code == 429 or (exc.status_code is not None and exc.status_code >= 500):
            return error_response(
                "SEARCH_SERVICE_UNAVAILABLE",
                "Search service is temporarily unavailable.",
            )
        if exc.status_code in (401, 403):
            return error_response(
                "SEARCH_API_ERROR",
                "Search service authentication failed.",
            )
        return error_response(
            "SEARCH_API_ERROR",
            f"Search API rejected the request (HTTP {exc.status_code}).",
        )

    return error_response(
        "SEARCH_API_ERROR",
        "Search API returned an unreadable response.",
    )


def web_search(
    query: str | None = None,
    max_results: int = _DEFAULT_MAX_RESULTS,
) -> dict[str, Any]:
    """Search the internet for relevant information and return structured results.

    Requires the ``TAVILY_API_KEY`` environment variable.

    Args:
        query: Non-empty search query string.
        max_results: Maximum number of results to return (1 to 10). Defaults to 5.

    Returns:
        A JSON-serializable dictionary with ``ok``, ``query``, ``results``,
        and ``total_results`` on success, or ``ok: False`` and ``error`` on failure.
    """
    if not isinstance(query, str) or not query.strip():
        return error_response(
            "INVALID_QUERY",
            "Parameter 'query' must be a non-empty string.",
        )

    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not (_MIN_RESULTS <= max_results <= _MAX_RESULTS_LIMIT)
    ):
        return error_response(
            "INVALID_MAX_RESULTS",
            f"Parameter 'max_results' must be an integer between {_MIN_RESULTS} and {_MAX_RESULTS_LIMIT}.",
        )

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return error_response(
            "SEARCH_SERVICE_UNAVAILABLE",
            "Search service is not configured. Missing TAVILY_API_KEY environment variable.",
        )

    clean_query = query.strip()

    try:
        data = request_json(
            _TAVILY_SEARCH_URL,
            method="POST",
            headers={"Authorization": f"Bearer {api_key}"},
            json_body={
                "query": clean_query,
                "max_results": max_results,
            },
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except HttpRequestError as exc:
        return _map_http_error(exc)
    except Exception:
        return error_response(
            "SEARCH_SERVICE_UNAVAILABLE",
            "Search service request failed unexpectedly.",
        )

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        return error_response(
            "SEARCH_API_ERROR",
            "Search API returned an unexpected payload.",
        )

    formatted_results: list[dict[str, str]] = []
    for item in raw_results[:max_results]:
        if not isinstance(item, dict):
            return error_response(
                "SEARCH_API_ERROR",
                "Search API returned a malformed result item.",
            )
        formatted_results.append(
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("content") or item.get("snippet") or ""),
            }
        )

    return {
        "ok": True,
        "query": clean_query,
        "results": formatted_results,
        "total_results": len(formatted_results),
    }
