"""FastAPI application: REST API + the built React app as static files."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import ensure_dirs, get_settings
from .db import init_db

log = logging.getLogger("labelloop")
STATIC_DIR = Path(os.environ.get("LL_STATIC_DIR", Path(__file__).resolve().parent.parent / "static"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = get_settings()
    ensure_dirs(s)
    init_db()
    stop = threading.Event()
    if os.environ.get("LL_EMBEDDED_WORKER") == "1":
        from .worker import loop, recover_interrupted

        recover_interrupted()
        threading.Thread(target=loop, args=(stop,), daemon=True, name="worker").start()
        log.info("embedded worker started")
    if os.environ.get("LL_WARMUP") == "1":
        # Load models at boot so the first click in the demo isn't slow.
        def _warm():
            from .ml.registry import get_models

            m = get_models()
            for part in (m.zero_shot, m.segmenter):
                try:
                    getattr(part, "_load", lambda: None)()
                except Exception:
                    log.exception("warm-up failed for %s", part.name)

        threading.Thread(target=_warm, daemon=True).start()
    log.info("LabelLoop API ready (backend=%s device=%s)", s.ml_backend, s.device)
    yield
    stop.set()


def create_app() -> FastAPI:
    app = FastAPI(title="LabelLoop", version="1.0.0", lifespan=lifespan)
    s = get_settings()
    app.add_middleware(
        CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):  # client-side routing fallback
            f = STATIC_DIR / full_path
            if full_path and f.is_file():
                return FileResponse(f)
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
