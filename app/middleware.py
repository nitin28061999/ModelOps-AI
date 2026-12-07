
import logging
import re
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.request_context import request_id_context

logger = logging.getLogger("modelops.http")

REQUEST_ID_PATTERN = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


class RequestIDMiddleware:
    """Attach a correlation ID and log HTTP request completion."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._get_request_id(scope)
        token = request_id_context.set(request_id)

        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")
        status_code = 500
        started_at = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]

                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ]
                headers.append(
                    (b"x-request-id", request_id.encode("ascii"))
                )

                message = {**message, "headers": headers}

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)

        except Exception:
            logger.exception(
                "Unhandled exception during HTTP request",
                extra={
                    "http_method": method,
                    "http_path": path,
                    "http_status_code": status_code,
                },
            )
            raise

        finally:
            duration_ms = round(
                (time.perf_counter() - started_at) * 1000,
                2,
            )

            logger.info(
                "HTTP request completed",
                extra={
                    "http_method": method,
                    "http_path": path,
                    "http_status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )

            request_id_context.reset(token)

    @staticmethod
    def _get_request_id(scope: Scope) -> str:
        headers = dict(scope.get("headers", []))
        incoming_id = headers.get(b"x-request-id", b"").decode(
            "ascii",
            errors="ignore",
        )

        if REQUEST_ID_PATTERN.fullmatch(incoming_id):
            return incoming_id

        return str(uuid.uuid4())
