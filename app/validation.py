from io import BytesIO
from PIL import Image, ImageOps
from fastapi import HTTPException

LIMIT = 10 * 1024 * 1024


def decode(data, mime):
    if not data:
        raise HTTPException(400, "Le fichier est vide.")
    if len(data) > LIMIT:
        raise HTTPException(413, "Image trop lourde (10 Mio maximum).")
    if mime not in ("image/jpeg", "image/png", "application/octet-stream", None):
        raise HTTPException(415, "Choisis un fichier JPEG ou PNG.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise HTTPException(415, "Format non accepté.")
            if image.width * image.height > 16_000_000:
                raise HTTPException(413, "Image trop grande (16 mégapixels maximum).")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(413, "Dimensions excessives.")
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(400, "Image illisible ou endommagée.")
