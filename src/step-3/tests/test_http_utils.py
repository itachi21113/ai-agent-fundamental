"""Tests for the shared HTTPX JSON request helper."""

from unittest.mock import patch

import httpx
import pytest

from tools._utils import HttpRequestError, request_json


def test_request_json_uses_httpx_and_returns_json_object() -> None:
    response = httpx.Response(
        200,
        json={"ready": True},
        request=httpx.Request("GET", "https://example.test"),
    )

    with patch("tools._utils.httpx.request", return_value=response) as request:
        assert request_json("https://example.test", timeout=2) == {"ready": True}

    assert request.call_args.kwargs["timeout"] == 2


def test_request_json_reports_timeout_without_url_or_sensitive_data() -> None:
    with patch(
        "tools._utils.httpx.request",
        side_effect=httpx.ReadTimeout("secret-token"),
    ):
        with pytest.raises(HttpRequestError) as error:
            request_json("https://example.test/?key=secret-token")

    assert error.value.kind == "timeout"
    assert "secret-token" not in str(error.value)
