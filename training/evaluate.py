"""Compare chaque candidat au modèle stable sur la même validation fixe."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from prepare_data import ROOT, TASKS, CLASSES, config, digest, inside, prepare, save

sys.path.insert(0, str(ROOT))


def candidate(task, cfg, run, signature):
    key, filename = TASKS[task]
    parent = inside(ROOT, cfg["models"]["candidate_" + key])
    if not parent.is_dir():
        raise FileNotFoundError(f"Aucun entraînement complet dans {parent}")
    choices = []
    for folder in parent.iterdir():
        if run and folder.name != run:
            continue
        path = folder / "metrics.json"
        if not path.is_file() or not (folder / filename).is_file():
            continue
        report = json.loads(path.read_text(encoding="utf8"))
        params = report["params"]
        if (params.get("smoke") is False and report.get("test")
                and params.get("split_sha256") == signature
                and report["run_id"] == folder.name):
            choices.append(folder)
    if len(choices) != 1:
        names = [p.name for p in choices]
        raise ValueError(f"{task} : choisir un entraînement complet avec --{task}-run. "
                         f"Exécutions compatibles : {names}")
    folder = choices[0]
    return folder / filename, folder.name


def load(task, path):
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if task == "resnet":
        from torchvision.models import resnet18
        if list(checkpoint.get("class_names", CLASSES)) != CLASSES:
            raise ValueError("Ordre de classes incompatible")
        net = resnet18(weights=None, num_classes=2)
    else:
        from app.unet import UNet
        net = UNet()
    net.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return net.eval()


def scores(task, net, base, rows, batch_size, device):
    import torch
    from torchvision.transforms import functional as tf
    net.to(device)
    side = 224 if task == "resnet" else 256
    correct = tp = fp = fn = 0
    dice = iou = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            xs, ys = [], []
            for row in rows[start:start + batch_size]:
                with Image.open(base / row["image"]) as im:
                    x = tf.to_tensor(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR))
                if task == "resnet":
                    x = tf.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                    ys.append(torch.tensor(row["label"]))
                else:
                    with Image.open(base / row["mask"]) as mask:
                        truth = mask.convert("L").resize((side, side), Image.Resampling.NEAREST)
                        ys.append(tf.pil_to_tensor(truth) > 127)
                xs.append(x)
            y = torch.stack(ys).to(device)
            logits = net(torch.stack(xs).to(device))
            if not torch.isfinite(logits).all():
                raise ValueError("Sortie non finie")
            if task == "resnet":
                pred = logits.argmax(1)
                correct += (pred == y).sum().item()
                tp += ((pred == 1) & (y == 1)).sum().item()
                fp += ((pred == 1) & (y == 0)).sum().item()
                fn += ((pred == 0) & (y == 1)).sum().item()
            else:
                pred = logits.sigmoid() > 0.5
                inter = (pred & y).sum((1, 2, 3))
                total = pred.sum((1, 2, 3)) + y.sum((1, 2, 3))
                dice += ((2 * inter + 1e-7) / (total + 1e-7)).sum().item()
                iou += ((inter + 1e-7) / (total - inter + 1e-7)).sum().item()
    n = len(rows)
    if task == "unet":
        return {"dice": dice/n, "iou": iou/n}
    return {"accuracy": correct/n, "precision": tp/max(tp+fp, 1),
            "recall": tp/max(tp+fn, 1), "f1": 2*tp/max(2*tp+fp+fn, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resnet-run")
    parser.add_argument("--unet-run")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Taille de lot invalide")
    import torch
    cfg = config()
    if cfg["unet"]["threshold"] != 0.5:
        raise ValueError("Aligner le seuil avec celui du script train_unet.py (0.5)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = {"split": "validation", "config_sha256": digest(ROOT / "params.yaml"), "models": {}}
    for task, (key, _) in TASKS.items():
        base, rows, info = prepare(task, cfg)
        path, run = candidate(task, cfg, getattr(args, task + "_run"), info["split_sha256"])
        pair = {"data": info, "run_id": run}
        for role, file in [("stable", inside(ROOT, cfg["models"][key])), ("candidate", path)]:
            print(f"Évaluation {task} {role} sur {device}", flush=True)
            metrics = scores(task, load(task, file), base, rows["validation"], args.batch_size, device)
            pair[role] = {"path": file.relative_to(ROOT).as_posix(),
                          "sha256": digest(file), "metrics": metrics}
            print(metrics)
        result["models"][task] = pair
    save(inside(ROOT, cfg["evaluation"]["report_path"]), result)


if __name__ == "__main__":
    main()
