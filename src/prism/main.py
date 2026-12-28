import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from prometheus_client import make_asgi_app
from starlette.exceptions import HTTPException

from prism.api.admin import router as admin_router
from prism.api.chat import router as chat_router
from prism.api.dashboard import router as dashboard_router
from prism.api.errors import on_http_error, on_invalid_request
from prism.api.health import router as health_router
from prism.api.limits import BodyLimit
from prism.api.status import router as status_router
from prism.config import settings
from prism.core import accounting, chats, heartbeat
from prism.core.redis_client import redis_client
from prism.core.router import PROVIDERS
from prism.db.session import engine
from prism.observability.tracing import setup_tracing


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    setup_tracing(settings.otel_endpoint)
    background = [
        asyncio.create_task(chats.keep_tidy()),
        asyncio.create_task(heartbeat.keep_beating()),
        asyncio.create_task(accounting.keep_noting_spending()),
    ]
    yield
    for task in background:
        task.cancel()
    # They may be holding a database connection, so wait until they let go.
    await asyncio.gather(*background, return_exceptions=True)
    await chats.close()
    for provider in PROVIDERS.values():
        await provider.close()
    await engine.dispose()
    await redis_client.aclose()


app = FastAPI(title="Prism LLM Gateway", version="0.4.0", lifespan=lifespan)

FastAPIInstrumentor.instrument_app(app)
app.add_middleware(BodyLimit)
app.add_exception_handler(HTTPException, on_http_error)
app.add_exception_handler(RequestValidationError, on_invalid_request)
app.mount("/metrics", make_asgi_app())

app.include_router(health_router)
app.include_router(status_router)
app.include_router(admin_router)
app.include_router(dashboard_router)
app.include_router(chat_router)
