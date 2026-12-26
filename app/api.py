from fastapi import APIRouter, Request, HTTPException, UploadFile
from .validation import decode, LIMIT
from .inference import predict

router = APIRouter()


def ready(request):
    if request.app.state.models is None:
        raise HTTPException(503, request.app.state.problem)
    return request.app.state.models


@router.get("/health")
def health(request: Request):
    ready(request)
    return {"status": "healthy", "resnet18_loaded": True, "unet_loaded": True}


@router.get("/model-card")
def model_card(request: Request):
    return ready(request)[2]


@router.post("/predict")
def prediction(request: Request, file: UploadFile):
    image = decode(file.file.read(LIMIT + 1), file.content_type)
    return predict(image, ready(request))
