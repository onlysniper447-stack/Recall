from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from recall_api import db as database
from recall_api.providers.base import ProviderError, ProviderNotConfigured
from recall_api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_engine()
    database.create_schema()
    yield


app = FastAPI(title="RECALL API", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(ProviderNotConfigured)
async def _not_configured(_: Request, exc: ProviderNotConfigured):
    return JSONResponse(status_code=503, content={"error": {"code": "provider_not_configured", "message": str(exc)}})


@app.exception_handler(ProviderError)
async def _provider_error(_: Request, exc: ProviderError):
    # Surface the failure. Never return a fabricated reconstruction.
    return JSONResponse(status_code=502, content={"error": {"code": "provider_error", "message": str(exc)}})


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
