"""Contrôle les jeux déjà séparés et produit un inventaire sans modifier les images."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"resnet": ("classification", "best_resnet18.pth"),
         "unet": ("segmentation", "best_unet.pth")}
CLASSES = ["Negative", "Positive"]


def config():
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(f.name, path)


def inside(base, value):
    path = (base / value).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Chemin hors du dossier prévu : {path}")
    return path


def inspect_image(path):
    with Image.open(path) as img:
        img.load()
        return img.size


def prepare(task, cfg):
    key, _ = TASKS[task]
    settings = cfg["data"][key]
    base = inside(ROOT, settings["path"])
    manifest = inside(ROOT, settings["splits"])
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    counts, seen, masks = {}, {}, set()
    inventory = hashlib.sha256()
    for split in ("train", "validation", "test"):
        records = rows[split]
        if not isinstance(records, list) or not records:
            raise ValueError(f"{key}/{split} vide ou invalide")
        labels = [0, 0]
        for record in records:
            image = inside(base, record["image"])
            size = inspect_image(image)
            fingerprint = digest(image)
            if fingerprint in seen and seen[fingerprint] != split:
                raise ValueError(f"Fuite entre {seen[fingerprint]} et {split} : {image}")
            seen[fingerprint] = split
            inventory.update(fingerprint.encode())
            if task == "resnet":
                label = record["label"]
                if type(label) is not int or label not in (0, 1) or image.parent.name != CLASSES[label]:
                    raise ValueError(f"Étiquette incorrecte : {image}")
                labels[label] += 1
            else:
                mask = inside(base, record["mask"])
                if mask in masks or mask.stem != image.stem or inspect_image(mask) != size:
                    raise ValueError(f"Masque incompatible ou réutilisé : {mask}")
                masks.add(mask)
                inventory.update(digest(mask).encode())
        counts[split] = {"count": len(records)}
        if task == "resnet":
            if min(labels) == 0:
                raise ValueError(f"Classe absente de {split}")
            counts[split]["classes"] = dict(zip(CLASSES, labels))
        print(key, split, counts[split])
    info = {"split_sha256": digest(manifest), "content_sha256": inventory.hexdigest(),
            "counts": counts}
    return base, rows, info


if __name__ == "__main__":
    settings = config()
    report = {task: prepare(task, settings)[2] for task in TASKS}
    save(ROOT / "reports/data_validation.json", report)
    print("Données vérifiées : reports/data_validation.json")
