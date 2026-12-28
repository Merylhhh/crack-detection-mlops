from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from .model_loader import load_models
from .api import router
from .interface import PAGE


@asynccontextmanager
async def lifespan(app):
    app.state.models = None
    try:
        app.state.models = load_models()
    except Exception as exc:
        logging.exception("Chargement des modèles impossible")
        app.state.problem = f"Modèles indisponibles ({type(exc).__name__}). Vérifie le terminal."
    yield


app = FastAPI(title="Détection des fissures", lifespan=lifespan)
app.include_router(router)


@app.get("/", include_in_schema=False)
@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui():
    return HTMLResponse(PAGE)
