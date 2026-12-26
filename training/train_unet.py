"""À exécuter depuis le projet. Voir --help pour les options."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "segmentation"
NAME = "UNet"
SIZE = 256
CLASSES = ["Negative", "Positive"]


def read_splits():
    manifest = DATA / "splits.json"
    splits = json.loads(manifest.read_text(encoding="utf-8-sig"))
    seen = set()
    for split in ("train", "validation", "test"):
        rows = splits[split]
        if not rows:
            raise ValueError(f"Ensemble vide : {split}")
        for row in rows:
            path = (DATA / row["image"]).resolve()
            if not path.is_relative_to(DATA.resolve()) or not path.is_file():
                raise ValueError(f"Image absente ou chemin invalide : {path}")
            if path in seen:
                raise ValueError(f"Image répétée : {path}")
            seen.add(path)
            mask = (DATA / row["mask"]).resolve()
            if not mask.is_relative_to(DATA.resolve()) or not mask.is_file() or mask.stem != path.stem:
                raise ValueError(f"Masque absent ou incorrect : {mask}")
        print(f"{split} : {len(rows)} exemples")
    return splits, hashlib.sha256(manifest.read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="Vérifier les chemins sans entraîner")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-version", default="non-renseignee")
    parser.add_argument("--smoke", action="store_true", help="Un seul lot par ensemble, hors test final")

    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        parser.error("epochs, batch-size et lr doivent être positifs")
    splits, signature = read_splits()
    if args.check_data:
        return

    import mlflow
    import torch
    from torch.utils.data import DataLoader
    from torchvision.transforms import functional as TF
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Calcul sur {device}", flush=True)
    epochs = 1 if args.smoke else args.epochs

    class Samples:
        def __init__(self, split):
            self.rows = splits[split]
            self.train = split == "train"

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(DATA / row["image"]) as source:
                image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            with Image.open(DATA / row["mask"]) as source:
                mask = source.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)
            if self.train and random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if self.train and random.random() < 0.5:
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            return TF.to_tensor(image), (TF.pil_to_tensor(mask) > 127).float()

    loaders = {
        split: DataLoader(Samples(split), batch_size=args.batch_size,
                          shuffle=split == "train", num_workers=0)
        for split in ("train", "validation", "test")
    }

    from app.unet import UNet
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def epoch(split):
        training = split == "train"
        model.train(training)
        total_loss = count = 0
        dice = iou = 0.0
        axes, eps = (1, 2, 3), 1e-7
        with torch.set_grad_enabled(training):
            for x, y in loaders[split]:
                x, y = x.to(device), y.to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                probs = logits.sigmoid()
                overlap = (probs * y).sum(axes)
                soft = (2 * overlap + eps) / (probs.sum(axes) + y.sum(axes) + eps)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y) + 1 - soft.mean()
                if not torch.isfinite(loss):
                    raise ValueError("Perte non finie")
                if training:
                    loss.backward()
                    optimizer.step()
                count += len(x)
                total_loss += loss.item() * len(x)
                pred = (probs.detach() > 0.5).float()
                inter = (pred * y).sum(axes)
                total = pred.sum(axes) + y.sum(axes)
                dice += ((2 * inter + eps) / (total + eps)).sum().item()
                iou += ((inter + eps) / (total - inter + eps)).sum().item()
                if args.smoke:
                    break
        return {"loss": total_loss / count, "dice": dice / count, "iou": iou / count}

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("Crack-segmentation")
    with mlflow.start_run(run_name=NAME + ("-essai" if args.smoke else "-candidat")) as run:
        version = run.info.run_id
        folder = ROOT / "outputs" / NAME / version
        folder.mkdir(parents=True, exist_ok=True)
        weights = folder / "best_unet.pth"
        params = dict(vars(args), epochs=epochs, architecture=NAME, image_size=SIZE,
                      optimizer="Adam", device=str(device), split_sha256=signature,
                      git_commit=git_commit(), torch_version=str(torch.__version__))
        pointer = DATA.with_suffix(".dvc")
        if pointer.is_file():
            import yaml
            entry = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]
            params["dvc_hash"] = entry.get("md5", "inconnu")
            mlflow.log_artifact(str(pointer))
        mlflow.log_params(params)
        mlflow.set_tag("model_version", version)
        best = -1.0
        history = []
        for step in range(1, epochs + 1):
            metrics = {}
            for split in ("train", "validation"):
                values = epoch(split)
                metrics.update({f"{split}_{k}": v for k, v in values.items()})
            mlflow.log_metrics(metrics, step=step)
            history.append(metrics)
            print(f"Epoch {step}/{epochs}", metrics, flush=True)
            score = metrics["validation_dice"]
            if score > best:
                best, best_step = score, step
                torch.save(model.state_dict(), weights)
        mlflow.log_metrics({"best_epoch": best_step, "best_validation_dice": best})
        results = {"run_id": version, "params": params, "history": history,
                   "best_epoch": best_step}
        if not args.smoke:
            state = torch.load(weights, map_location=device, weights_only=True)
            model.load_state_dict(state)
            results["test"] = epoch("test")
            mlflow.log_metrics({"test_" + k: v for k, v in results["test"].items()})
            mlflow.log_artifact(str(weights), artifact_path="models")
            print("Test final :", results["test"])
        else:
            weights.unlink()
        report = folder / "metrics.json"
        report.write_text(json.dumps(results, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(report))
        print("Résultats :", folder)


if __name__ == "__main__":
    main()
