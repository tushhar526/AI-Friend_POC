from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.api.routes.demo import ui_router as demo_ui_router
from app.core.config import get_settings
from app.core.logging_setup import setup_logging
from app.workers.queue import get_worker


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    worker = get_worker()
    if get_settings().worker_enabled:
        await worker.start()
    yield
    if get_settings().worker_enabled:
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
    app.include_router(api_router, prefix="/api/v1")
    if settings.demo_mode:
        app.include_router(demo_ui_router)
    return app


app = create_app()