import pytest
from PIL import Image

def test_shapes():
    pytest.importorskip("torch")
    from app.preprocessing import preprocess_resnet, preprocess_unet
    image = Image.new("RGB", (400, 200))
    assert tuple(preprocess_resnet(image).shape) == (3, 224, 224)
    assert tuple(preprocess_unet(image).shape) == (3, 256, 256)
