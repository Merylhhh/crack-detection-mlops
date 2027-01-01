from .crack_metrics import install_metrics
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

        print("Models loaded successfully")

    except Exception as exc:

        logging.exception(
            "Chargement des modèles impossible"
        )

        app.state.problem = (
            f"Modèles indisponibles "
            f"({type(exc).__name__}). "
            "Vérifie le terminal."
        )

    yield


app = FastAPI(
    title="Crack Detection MLOps",
    description=(
        "API de classification et de segmentation "
        "des fissures avec ResNet-18 et U-Net"
    ),
    version="1.0.0",
    lifespan=lifespan
)


app.include_router(router)
install_metrics(app)


@app.get("/", include_in_schema=False)
@app.get(
    "/ui",
    response_class=HTMLResponse,
    include_in_schema=False
)
def ui():
    return HTMLResponse(PAGE)