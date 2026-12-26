import base64
from io import BytesIO
from PIL import Image


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def predict(image, models):
    import torch
    from .preprocessing import preprocess_resnet, preprocess_unet
    classifier, segmenter, card = models
    with torch.inference_mode():
        scores = classifier(preprocess_resnet(image)[None]).softmax(1)[0]
        index = int(scores.argmax())
        probs = segmenter(preprocess_unet(image)[None]).sigmoid()[0, 0]
        pixels = probs > card["segmentation"]["threshold"]
    mask = Image.fromarray(pixels.byte().numpy() * 255)
    image.thumbnail((1200, 1200))
    mask = mask.resize(image.size, Image.Resampling.NEAREST)
    overlay = image.copy()
    overlay.paste((245, 40, 32), (0, 0, *image.size), mask.point(lambda x: x // 2))
    return {
        "classification": {
            "label": card["classification"]["classes"][index],
            "confidence": float(scores[index]),
            "model_version": card["classification"]["version"]
        },
        "segmentation": {
            "crack_percentage": round(float(pixels.float().mean()) * 100, 3),
            "mask": png(mask), "overlay": png(overlay),
            "model_version": card["segmentation"]["version"]
        }
    }
