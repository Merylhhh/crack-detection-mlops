from io import BytesIO
from PIL import Image
from app.validation import decode

def test_rgb():
    data = BytesIO()
    Image.new("L", (10, 20)).save(data, "PNG")
    assert decode(data.getvalue(), "image/png").mode == "RGB"
