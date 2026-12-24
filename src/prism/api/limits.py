"""A limit on how much one request can make Prism hold in memory."""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from prism.api.errors import ApiError

# Room for images. The whole body is read before the API key gets checked.
MAX_BODY_BYTES = 50_000_000


def _too_big() -> ApiError:
    limit = f"{MAX_BODY_BYTES // 1_000_000} MB"
    return ApiError(413, f"Requests can be at most {limit}", "request_too_large")


class BodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        size = int(declared) if declared.isdigit() else 0
        read = 0

        async def limited() -> Message:
            nonlocal read
            if size > MAX_BODY_BYTES:
                raise _too_big()
            message = await receive()
            read += len(message.get("body", b""))
            if read > MAX_BODY_BYTES:
                raise _too_big()
            return message

        await self._app(scope, limited, send)
