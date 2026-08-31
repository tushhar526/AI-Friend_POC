import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.api.routes.demo import ui_router as demo_ui_router
from app.core.config import get_settings
from app.core.errors import ProviderError
from app.core.logging_setup import setup_logging
from app.workers.queue import get_worker

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    # Make the configured HF token visible to huggingface_hub (used by
    # Pocket TTS voice cloning). huggingface_hub reads the `HF_TOKEN` env
    # var; in Docker compose it is already exported via env_file, this covers
    # local/dev runs from .env too.
    settings = get_settings()
    if settings.hf_token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = settings.hf_token
    worker = get_worker()
    if settings.worker_enabled:
        await worker.start()
    yield
    if settings.worker_enabled:
        await worker.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ProviderError)
    async def provider_error_handler(request: Request, exc: ProviderError):
        logger.warning(
            "%s: %s (provider=%s, operation=%s)",
            type(exc).__name__,
            exc,
            exc.provider,
            exc.operation,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.user_message},
            headers={"X-Error-Code": type(exc).__name__},
        )

    app.include_router(api_router, prefix="/api/v1")
    if settings.demo_mode:
        app.include_router(demo_ui_router)
    return app


app = create_app()