"""Errors in the shape OpenAI clients expect.

`detail` repeats the message as plain text, for apps that read FastAPI's format.
"""

from collections.abc import Mapping

from fastapi import HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

_TYPES = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}


class ApiError(HTTPException):
    def __init__(
        self,
        status_code: int,
        message: str,
        code: str | None = None,
        param: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(status_code, message, dict(headers or {}))
        self.code = code
        self.param = param


def error_body(
    status: int, message: str, code: str | None = None, param: str | None = None
) -> dict[str, object]:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return {
        "message": message,
        "type": _TYPES.get(status, kind),
        "param": param,
        "code": code,
    }


def _is_gateway(request: Request) -> bool:
    return request.url.path.startswith("/v1/")


async def on_http_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, StarletteHTTPException)
    if not _is_gateway(request):
        return await http_exception_handler(request, exc)
    message = str(exc.detail)
    code, param = getattr(exc, "code", None), getattr(exc, "param", None)
    body = {
        "error": error_body(exc.status_code, message, code, param),
        "detail": message,
    }
    return JSONResponse(body, exc.status_code, headers=exc.headers)


async def on_invalid_request(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RequestValidationError)
    if not _is_gateway(request):
        return await request_validation_exception_handler(request, exc)
    first = exc.errors()[0]
    field = ".".join(str(part) for part in first["loc"][1:])
    message = f"{field}: {first['msg']}" if field else str(first["msg"])
    body = {"error": error_body(400, message, param=field or None), "detail": message}
    return JSONResponse(body, 400)
