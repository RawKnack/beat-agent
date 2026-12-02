import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.audio_routes import router as audio_router
from app.api.chat_routes import router as chat_router
from app.api.sync_routes import router as sync_router
from app.config import settings

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    for directory in (settings.uploads_dir, settings.outputs_dir, settings.processed_dir):
        directory.mkdir(parents=True, exist_ok=True)
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Beat Agent API started. Data root: %s", settings.data_dir.resolve())
    yield
    logger.info("Beat Agent API shutting down.")


app = FastAPI(
    title="Beat Agent API",
    description=(
        "Beat Agent API — Audio analysis, neural beat/downbeat tracking, "
        "variable-tempo grid generation, two-track synchronization, and chat-based editing."
    ),
    version="0.4.0",
    lifespan=lifespan,
)

static_path = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

app.include_router(audio_router, prefix="/api/v1/audio", tags=["audio"])
app.include_router(sync_router, prefix="/api/v1/audio", tags=["sync"])
app.include_router(chat_router, prefix="/api/v1/chat", tags=["chat"])


@app.get("/", summary="Interactive Web Audio Editor Frontend")
def index():
    return FileResponse(
        static_path / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/health", tags=["health"], summary="Liveness check")
def health_check():
    return {"status": "ok", "version": "0.4.0"}
