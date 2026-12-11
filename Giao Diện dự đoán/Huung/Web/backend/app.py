"""FastAPI server: inference API + (optionally) the built frontend.

Run from Web/backend:
    .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

log = logging.getLogger("voronoi")


class _Pending:
    """Placeholder until the background loader has imported torch and the models."""

    ready = False
    error: str | None = None


engine = _Pending()
validate = None
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def _load_models() -> None:
    """Import torch/sklearn and load the checkpoints exactly once, off the event loop,
    so the server accepts connections (and reports "loading") immediately."""
    global engine, validate
    try:
        import inference

        loaded = inference.Engine()
        loaded.load()
        validate = inference.validate
        engine = loaded
        log.warning("Models loaded in %.2f s", loaded.load_seconds)
    except Exception as exc:  # keep serving so the UI can show the error
        engine.error = f"{type(exc).__name__}: {exc}"
        log.exception("Model loading failed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_load_models, name="model-loader", daemon=True).start()
    yield


app = FastAPI(title="Voronoi buckling inference", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2048)


class DesignIn(BaseModel):
    nx: float
    kx: float
    ky: float
    kz: float
    T_STIFF: float
    STIFF_H: float
    T_SKIN: float


@app.get("/api/status")
def status():
    return {"ready": engine.ready, "error": engine.error}


@app.get("/api/config")
def config():
    if not engine.ready:
        raise HTTPException(503, engine.error or "Models are still loading")
    return engine.config()


@app.get("/api/inp-model")
def inp_model():
    """Mesh, sections, reference points and loads of CS_Orthogrid_Buckle.inp (read-only)."""
    from inp_model import INP_PATH, load_model

    if not INP_PATH.is_file():
        raise HTTPException(404, f"{INP_PATH.name} not found next to the Web/ folder")
    try:
        return load_model()
    except Exception as exc:
        log.exception("Reading the .inp file failed")
        raise HTTPException(500, f"Could not read {INP_PATH.name}: {type(exc).__name__}: {exc}") from exc


@app.post("/api/predict")
def predict(design: DesignIn):
    if not engine.ready:
        raise HTTPException(503, engine.error or "Models are still loading")
    params = design.model_dump()
    errors = validate(params)
    if errors:
        raise HTTPException(422, {"message": "Invalid parameters", "fields": errors})
    params["nx"] = int(params["nx"])
    try:
        return engine.predict(params)
    except Exception as exc:
        log.exception("Inference failed")
        raise HTTPException(500, f"Inference failed: {type(exc).__name__}: {exc}") from exc


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIST / "index.html")
