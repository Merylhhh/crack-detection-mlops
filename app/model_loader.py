import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models"


def load_models():
    import torch
    from torchvision.models import resnet18
    from .unet import UNet

    card = json.loads((ROOT / "model_card.json").read_text(encoding="utf8"))

    def read(name, task):
        data = (ROOT / name).read_bytes()
        from io import BytesIO
        card[task]["version"] = "sha256-" + hashlib.sha256(data).hexdigest()[:16]
        return torch.load(BytesIO(data), map_location="cpu", weights_only=True)

    checkpoint = read("best_resnet18.pth", "classification")
    labels = list(checkpoint.get("class_names", ["Negative", "Positive"]))
    if sorted(labels) != ["Negative", "Positive"]:
        raise ValueError("Classes de ResNet incompatibles")
    card["classification"]["classes"] = labels
    classifier = resnet18(weights=None, num_classes=2)
    classifier.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    segmenter = UNet()
    weights = read("best_unet.pth", "segmentation")
    segmenter.load_state_dict(weights.get("model_state_dict", weights))
    return classifier.eval(), segmenter.eval(), card
