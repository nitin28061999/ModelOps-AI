import asyncio
import json
import logging

import pytest

from app.logging_config import JSONFormatter
from app.middleware import RequestIDMiddleware
from app.request_context import get_request_id


def test_unhandled_exception_is_logged_and_reraised():
    request_id = "middleware-exception-test"

    async def broken_app(scope, receive, send):
        raise RuntimeError("simulated middleware test failure")

    middleware = RequestIDMiddleware(broken_app)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/test/failure",
        "raw_path": b"/test/failure",
        "query_string": b"",
        "headers": [
            (b"x-request-id", request_id.encode("ascii")),
        ],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
    }

    async def receive():
        return {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }

    async def send(message):
        pass

    class JSONCaptureHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.messages = []

        def emit(self, record):
            self.messages.append(
                json.loads(JSONFormatter().format(record))
            )

    logger = logging.getLogger("modelops.http")
    handler = JSONCaptureHandler()
    handler.setLevel(logging.INFO)
    logger.addHandler(handler)

    try:
        with pytest.raises(
            RuntimeError,
            match="simulated middleware test failure",
        ):
            asyncio.run(middleware(scope, receive, send))
    finally:
        logger.removeHandler(handler)

    exception_log = next(
        entry for entry in handler.messages
        if entry["message"] == "Unhandled exception during HTTP request"
    )

    completion_log = next(
        entry for entry in handler.messages
        if entry["message"] == "HTTP request completed"
    )

    assert exception_log["request_id"] == request_id
    assert exception_log["http_method"] == "GET"
    assert exception_log["http_path"] == "/test/failure"
    assert exception_log["http_status_code"] == 500
    assert "simulated middleware test failure" in exception_log["exception"]

    assert completion_log["request_id"] == request_id
    assert completion_log["http_method"] == "GET"
    assert completion_log["http_status_code"] == 500
    assert "duration_ms" in completion_log

    assert get_request_id() == "-"
