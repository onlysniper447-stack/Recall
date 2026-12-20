from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from recall_api.config import get_settings
from recall_api.embeddings.base import EmbeddingError
from recall_api.providers.base import ProviderError, ProviderNotConfigured
from recall_api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.auto_migrate:
        from recall_api.migrate import upgrade
        upgrade(settings.database_url)
    from recall_api import db as database
    database.init_engine()
    yield


app = FastAPI(
    title="RECALL API",
    version="0.2.0",
    description="Memory infrastructure for intelligent agents. Schema changes are managed by Alembic.",
    lifespan=lifespan,
)
app.include_router(router)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(ProviderNotConfigured)
async def _not_configured(_: Request, exc: ProviderNotConfigured):
    return _error(503, "provider_not_configured", str(exc))


@app.exception_handler(ProviderError)
async def _provider_error(_: Request, exc: ProviderError):
    # Surface the failure. Never return a fabricated reconstruction.
    return _error(502, "provider_error", str(exc))


@app.exception_handler(EmbeddingError)
async def _embedding_error(_: Request, exc: EmbeddingError):
    return _error(502, "embedding_error", str(exc))


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
