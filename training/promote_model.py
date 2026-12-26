"""Contrôle de promotion. Les poids de production ne sont jamais écrasés."""
import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

from prepare_data import ROOT, TASKS, config, digest, inside, save

REQUIRED = {"resnet": ("accuracy", "precision", "recall", "f1"), "unet": ("dice", "iou")}


def ratio(value):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Valeur hors de [0,1] : {value}")
    return value


def decide(models, rules):
    tolerance = ratio(rules["max_metric_regression"])
    failures = []
    for task, names in REQUIRED.items():
        for name in names:
            minimum = ratio(rules[task]["min_" + name])
            current = ratio(models[task]["stable"]["metrics"][name])
            value = ratio(models[task]["candidate"]["metrics"][name])
            if value < minimum:
                failures.append(f"{task}.{name} : {value:.4f} < seuil {minimum:.4f}")
            if current - value > tolerance + 1e-12:
                failures.append(f"{task}.{name} : baisse {current-value:.4f} > {tolerance:.4f}")
    return failures


def demo(rules):
    models = {}
    for task, names in REQUIRED.items():
        models[task] = {role: {"metrics": dict.fromkeys(names, 0.99)}
                        for role in ("stable", "candidate")}
    models["resnet"]["candidate"]["metrics"]["f1"] = 0.72
    reasons = decide(models, rules)
    print("SIMULATION — métriques fictives, aucune publication")
    if not reasons:
        raise ValueError("Les seuils actuels ne refusent pas le cas simulé.")
    print("MODEL REJECTED", *reasons, "Modèles stables inchangés.", sep="\n")
    save(ROOT / "reports/rejection_demo.json",
         {"simulation": True, "accepted": False, "reasons": reasons, "models": models})


def verify(report, cfg):
    if report["split"] != "validation" or report["config_sha256"] != digest(ROOT / "params.yaml"):
        raise ValueError("Configuration modifiée ou jeu incorrect. Relancer evaluate.py")
    for task, (key, filename) in TASKS.items():
        pair = report["models"][task]
        run = pair["run_id"]
        if not run or not run.isalnum():
            raise ValueError("Identifiant invalide")
        if digest(inside(ROOT, cfg["data"][key]["splits"])) != pair["data"]["split_sha256"]:
            raise ValueError("Répartition modifiée. Relancer evaluate.py")
        for role in ("stable", "candidate"):
            item = pair[role]
            file = inside(ROOT, item["path"])
            expected = inside(ROOT, cfg["models"][key]) if role == "stable" else (
                inside(ROOT, cfg["models"]["candidate_" + key]) / run / filename)
            if file != expected or digest(file) != item["sha256"]:
                raise ValueError(f"{task}/{role} a changé. Relancer evaluate.py")


def release(models, decision):
    parent = ROOT / "outputs/releases"
    parent.mkdir(parents=True, exist_ok=True)
    version = "_".join(models[t]["run_id"] for t in TASKS)
    dest = parent / version
    if dest.exists():
        raise FileExistsError(f"Version déjà préparée : {dest}")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        for task, (_, name) in TASKS.items():
            record = models[task]["candidate"]
            shutil.copyfile(inside(ROOT, record["path"]), folder / name)
            if digest(folder / name) != record["sha256"]:
                raise ValueError("Échec du contrôle de copie")
        save(folder / "promotion.json", decision)
        folder.rename(dest)
    print("Version validée pour la personne 2 :", dest)


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--demo-reject", action="store_true")
    options.add_argument("--publish", action="store_true", help="Préparer un lot local approuvé")
    args = parser.parse_args()
    cfg = config()
    rules = cfg["acceptance"]
    if args.demo_reject:
        demo(rules)
        return
    path = inside(ROOT, cfg["evaluation"]["report_path"])
    report = json.loads(path.read_text(encoding="utf8"))
    verify(report, cfg)
    failures = decide(report["models"], rules)
    decision = dict(report, accepted=not failures, reasons=failures, criteria=rules)
    save(inside(ROOT, cfg["evaluation"]["promotion_report"]), decision)
    if failures:
        print("MODEL REJECTED", *failures, "Modèles stables inchangés.", sep="\n")
        raise SystemExit(2)
    print("MODEL ACCEPTED — critères des deux modèles satisfaits")
    if args.publish:
        release(report["models"], decision)
    print("Les fichiers de models/ restent inchangés.")


if __name__ == "__main__":
    main()
