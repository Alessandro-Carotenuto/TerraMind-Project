"""Run the paired U-Net loss ablation and the held-out SNOWED evaluation."""

import argparse
import gc
import hashlib
import json
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from types import SimpleNamespace

import torch

from .checkpoints import CHECKPOINTS, weights_metadata
from .data import MODEL_SIZE, open_dataset, read_manifest
from .models import UNET_LR, UNetWaterSegmentation
from .plotting import comparison_images, pick_examples
from .run_io import read_json, save_json, write_csv
from .train_supervised import EFFECTIVE_BATCH, UNET_RUN, make_loader, run_experiment, validate
from .validate_baselines import evaluate_baselines


LOSSES = ("dice", "ce", "ce_dice")
SEED_COUNT = 5
SPLIT_COUNTS = {"train": 3034, "validation": 650, "test": 650}
SCORES = ("iou_water", "miou", "iou_water_group_mean")


def get_seeds(output, supplied):
    path = output / "seeds.json"
    if path.exists():
        seeds = read_json(path)
        if supplied is not None and list(supplied) != seeds:
            raise ValueError("I seed richiesti non coincidono con quelli già salvati.")
    else:
        seeds = list(supplied) if supplied is not None else random.SystemRandom().sample(range(1, 2**31), SEED_COUNT)
    if len(seeds) != SEED_COUNT or len(set(seeds)) != SEED_COUNT or any(not 0 < seed < 2**31 for seed in seeds):
        raise ValueError("Servono cinque seed distinti tra 1 e 2**31 − 1.")
    if not path.exists():
        save_json(path, seeds)
    return seeds


def validate_split(rows):
    if Counter(row["split"] for row in rows) != SPLIT_COUNTS or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Il manifest deve contenere gli split SNOWED originali e ID unici.")
    groups = {}
    for row in rows:
        if groups.setdefault(row["geographic_group"], row["split"]) != row["split"]:
            raise ValueError(f"Gruppo condiviso tra split: {row['geographic_group']}")
    return {split: [row for row in rows if row["split"] == split] for split in SPLIT_COUNTS}


def best_on_validation(results):
    # Stable tie-breaking within equal unrounded scores.
    return min(results, key=lambda row: (-row["iou_water"], LOSSES.index(row["loss"]), row["seed"]))


def train_all(args, root, splits, seeds, device, dtype, workers, deadline):
    results = []
    for seed in seeds:
        for loss in LOSSES:
            run = args.output_dir / "training" / f"{loss}-{seed}"
            run.mkdir(parents=True, exist_ok=True)
            marker = run / "completed.json"
            if marker.exists():
                result = read_json(marker)
            else:
                if perf_counter() >= deadline:
                    return None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"Training {loss} · seed {seed} · {len(results) + 1}/15", flush=True)
                options = SimpleNamespace(
                    output_dir=run, seed=seed, epochs=args.epochs, patience=args.epochs, batch=args.batch,
                )
                result = run_experiment(
                    UNET_RUN, root, splits["train"], splits["validation"], options, device, dtype, workers,
                    loss_kind=loss, deadline=deadline,
                )
                if result is None:
                    return None
                result = {
                    "loss": loss, "seed": seed, **result,
                    "checkpoint": (run / UNET_RUN / "best.pt").relative_to(args.output_dir).as_posix(),
                }
                save_json(marker, result)
            if not (args.output_dir / result["checkpoint"]).is_file():
                raise FileNotFoundError(result["checkpoint"])
            # Completed runs retain the best checkpoint. Only active optimizer states are needed for resume.
            (run / UNET_RUN / "last.pt").unlink(missing_ok=True)
            results.append(result)
            write_csv(args.output_dir / "validation_runs.csv", results)
    return results


def evaluate_all(args, root, rows, results, selected, device, dtype, workers, deadline):
    chosen_pairs = {(row["loss"], row["seed"]) for row in selected.values()}
    ordinary = make_loader(root, rows, args.batch, workers, device)
    groups = {row["sample_id"]: row["geographic_group"] for row in rows}
    examples = pick_examples(rows)
    table = []
    for row in results:
        loss, seed = row["loss"], row["seed"]
        folder = args.output_dir / "test" / f"{loss}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        cached = folder / "scores.json"
        previews = ({sample_id: folder / f"{sample_id}.npy" for sample_id in examples}
                    if (loss, seed) in chosen_pairs else None)
        if not cached.exists() or (previews and not all(path.is_file() for path in previews.values())):
            if perf_counter() >= deadline:
                return None
            print(f"Test {loss} · seed {seed}", flush=True)
            model = UNetWaterSegmentation(pretrained=False).to(device)
            state = torch.load(args.output_dir / row["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
            model.restore_trainable_state(state["model"])
            del state
            scores, samples, regions = validate(model, ordinary, device, dtype, groups, previews=previews)
            del model
            write_csv(folder / "per_sample.csv", samples)
            write_csv(folder / "per_group.csv", regions)
            save_json(cached, scores)
        table.append({"loss": loss, "seed": seed, "epoch": row["epoch"], **read_json(cached)})
        write_csv(args.output_dir / "test_runs.csv", table)
    return table


def summarize_test(output, results, selection, baselines):
    summary = []
    for loss in LOSSES:
        runs = [row for row in results if row["loss"] == loss]
        chosen = next(row for row in runs if row["seed"] == selection[loss]["seed"])
        row = {"method": loss, "n_seeds": len(runs), "selected_seed": chosen["seed"]}
        for key in SCORES:
            values = [result[key] for result in runs]
            row.update({f"{key}_mean": mean(values), f"{key}_sd": stdev(values), f"{key}_selected": chosen[key]})
        summary.append(row)
    for result in baselines:
        row = {"method": result["method"], "n_seeds": 1, "selected_seed": None}
        for key in SCORES:
            score = float(result[key])
            row.update({f"{key}_mean": score, f"{key}_sd": None, f"{key}_selected": None})
        summary.append(row)
    write_csv(output / "test_summary.csv", summary)

    paired = []
    for seed in sorted({row["seed"] for row in results}):
        by_loss = {row["loss"]: row for row in results if row["seed"] == seed}
        for loss in ("ce", "ce_dice"):
            paired.append({
                "seed": seed, "loss": loss, "reference": "dice",
                **{f"delta_{key}": by_loss[loss][key] - by_loss["dice"][key] for key in SCORES},
            })
    write_csv(output / "paired_loss_differences.csv", paired)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs=SEED_COUNT)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--session-hours", type=float, default=5.0, help="0 disables the session time budget")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0 or not 0 <= args.session_hours < float("inf"):
        parser.error("Epochs must be positive, workers and session-hours must be nonnegative")
    deadline = perf_counter() + args.session_hours * 3600 if args.session_hours else float("inf")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Attiva una GPU nelle impostazioni Kaggle.")
    dtype = None
    if device.type == "cuda" and args.precision == "auto":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    splits = validate_split(read_manifest(args.manifest))
    workers = args.workers if args.data_root.is_dir() else 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = get_seeds(args.output_dir, args.seeds)
    print(f"Seed training: {seeds}. Epoche per prova: {args.epochs}. Device: {device}.", flush=True)
    config = {
        "protocol": 1, "epochs": args.epochs, "seeds": seeds, "losses": list(LOSSES),
        "size": MODEL_SIZE, "lr": UNET_LR, "batch": args.batch, "effective_batch": EFFECTIVE_BATCH,
        "device": str(device), "precision": str(dtype or "float32"),
        "data_root": str(args.data_root.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "packages": {key: version(key) for key in ("torch", "numpy", "terratorch", "segmentation-models-pytorch")},
        "checkpoint": weights_metadata(CHECKPOINTS[:1]),
    }
    config_path = args.output_dir / "experiment.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Configurazione diversa. Usa una nuova cartella o ripristina quella salvata.")
    save_json(config_path, config)

    with open_dataset(args.data_root) as root:
        trained = train_all(args, root, splits, seeds, device, dtype, workers, deadline)
        if trained is None:
            print("Sessione sospesa al confine di un'epoca. Conserva results e rilancia il notebook.", flush=True)
            return
        selected = {loss: best_on_validation([row for row in trained if row["loss"] == loss]) for loss in LOSSES}
        selection = {"criterion": "global validation water IoU", "best_overall": best_on_validation(trained), "by_loss": selected}
        selection_path = args.output_dir / "selection.json"
        if selection_path.exists() and read_json(selection_path) != selection:
            raise RuntimeError("La selezione salvata prima del test non coincide con i risultati di validation.")
        save_json(selection_path, selection)
        best = selection["best_overall"]
        print(f"Scelto sulla validation: {best['loss']}, seed {best['seed']}, IoU {best['iou_water']:.2%}", flush=True)
        results = evaluate_all(args, root, splits["test"], trained, selected, device, dtype, workers, deadline)
        if results is None or perf_counter() >= deadline:
            print("Sessione sospesa. Conserva results e rilancia per completare il test.", flush=True)
            return
        if device.type == "cuda":
            torch.cuda.empty_cache()
        baseline_results = evaluate_baselines(
            args.data_root, args.manifest, args.output_dir / "baselines",
            split="test", device=str(device), seed=42, deadline=deadline,
        )
        if baseline_results is None:
            print("Sessione sospesa durante le baseline. Conserva results e rilancia il notebook.", flush=True)
            return
        summarize_test(args.output_dir, results, selected, baseline_results)
        comparison_images(args.output_dir, root, splits["test"], selected, best)
    print(f"Confronto finale: {args.output_dir / 'test_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
