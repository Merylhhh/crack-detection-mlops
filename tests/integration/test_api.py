import pytest
from fastapi.testclient import TestClient
from io import BytesIO
from PIL import Image
from app.main import app
from app.validation import LIMIT
from app.model_loader import ROOT

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

@pytest.mark.parametrize("data,mime,code", [
    (b"", "image/png", 400), (b"bad", "image/jpeg", 400),
    (b"%PDF", "application/pdf", 415), (b"x"*(LIMIT+1), "image/png", 413)])
def test_invalid(client, data, mime, code):
    assert client.post("/predict", files={"file": ("x", data, mime)}).status_code == code

def test_ui(client):
    assert "Analyser" in client.get("/ui").text
    assert client.post("/predict").status_code == 422

def test_models(client):
    if not all((ROOT / f).exists() for f in ("best_unet.pth","best_resnet18.pth")):
        assert client.get("/health").status_code == 503
        pytest.skip("Poids absents")
    assert client.get("/health").status_code == 200
    card = client.get("/model-card").json()
    data = BytesIO()
    Image.new("RGB",(128,64)).save(data,"PNG")
    result = client.post("/predict",files={"file":("x.png",data.getvalue(),"image/png")})
    assert result.status_code == 200
    j = result.json()
    for task in card:
        assert j[task]["model_version"] == card[task]["version"]
    assert 0 <= j["classification"]["confidence"] <= 1
    assert j["segmentation"]["mask"] and j["segmentation"]["overlay"]
