"""Train TerraMind Base on SNOWED with the comparison or U-Net recipe."""

import argparse
import gc
import hashlib
import json
import math
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .checkpoints import CHECKPOINTS, weights_metadata
from .data import MODEL_SIZE, load_sample, open_dataset, read_manifest, training_samples
from .metrics import metrics
from .models import UNET_LR, UNetWaterSegmentation, build_model, make_optimizer, segmentation_loss, unet_loss
from .run_io import write_csv


EFFECTIVE_BATCH = 8
UNET_RUN = "fine_tuning_unet"
BASELINES = (
    ("TerraMind zero-shot", 0.9478, 0.9264, 0.9229),
    ("NDWI", 0.9169, 0.8887, 0.9098),
    ("MNDWI", 0.9382, 0.9143, 0.9128),
)
PREVIOUS_SUPERVISED = (
    ("Decoder piccolo con TerraMind congelato (seed 42)", 13, 0.9706, 0.9583, 0.9427),
    ("Fine-tuning con decoder piccolo (seed 42)", 7, 0.9726, 0.9610, 0.9406),
)


class SnowedChips(Dataset):
    def __init__(self, root, rows, *, augmentation_seed=None):
        self.root = root
        self.rows = rows
        self.augmentation_seed = augmentation_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sample_id = self.rows[index]["sample_id"]
        image, mask = load_sample(self.root / sample_id, size=MODEL_SIZE)
        if self.augmentation_seed is not None:
            rng = np.random.default_rng([self.augmentation_seed, int(sample_id)])
            turns = int(rng.integers(4))
            image, mask = np.rot90(image, turns, (-2, -1)), np.rot90(mask, turns)
            for axis in (-2, -1):
                if rng.integers(2):
                    image, mask = np.flip(image, axis), np.flip(mask, axis)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask), sample_id


def batch_to_device(batch, device):
    image, mask, ids = batch
    return image.to(device, non_blocking=True), mask.to(device, dtype=torch.long, non_blocking=True), ids


def precision_context(device, dtype):
    return torch.autocast(device.type, dtype=dtype, enabled=dtype is not None)


def make_loader(root, rows, batch, workers, device, *, seed=None):
    chips = SnowedChips(root, rows, augmentation_seed=seed)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        chips, batch_size=batch, shuffle=seed is not None, generator=generator,
        num_workers=workers, pin_memory=device.type == "cuda",
    )


def train_epoch(model, loader, optimizer, scheduler, scaler, device, dtype, batch, loss_fn):
    model.train()
    accumulation = EFFECTIVE_BATCH // batch
    running_loss = 0.0
    updates = 0
    optimizer.zero_grad(set_to_none=True)
    for step, data in enumerate(loader):
        image, mask, _ = batch_to_device(data, device)
        with precision_context(device, dtype):
            loss = loss_fn(model(image).float(), mask)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Loss non finita al batch {step + 1}. Prova --precision fp32.")
        window_samples = min(EFFECTIVE_BATCH, len(loader.dataset) - (step // accumulation) * EFFECTIVE_BATCH)
        scaler.scale(loss * (len(image) / window_samples)).backward()
        running_loss += loss.item() * len(image)
        if (step + 1) % accumulation == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            params = [p for group in optimizer.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                updates += 1
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 200 == 0:
            print(f"  batch {step + 1}/{len(loader)}", flush=True)
    if not updates:
        raise RuntimeError("Nessun aggiornamento completato. Prova --precision fp32.")
    return running_loss / len(loader.dataset), updates


@torch.inference_mode()
def validate(model, loader, device, dtype, groups, *, previews=None):
    model.eval()
    totals = np.zeros(4, dtype=np.int64)
    by_group = {group: np.zeros(4, dtype=np.int64) for group in set(groups.values())}
    rows = []
    for data in loader:
        image, mask, ids = batch_to_device(data, device)
        with precision_context(device, dtype):
            logits = model(image)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Logit non finiti in validation")
        water = mask == 1
        predicted = logits.argmax(dim=1) == 1
        counts = torch.stack([
            (predicted & water).sum((1, 2)), (predicted & ~water).sum((1, 2)),
            (~predicted & water).sum((1, 2)), (~predicted & ~water).sum((1, 2)),
        ], dim=1).cpu().numpy()
        if previews:
            for index, sample_id in enumerate(ids):
                if sample_id in previews:
                    np.save(previews[sample_id], predicted[index].cpu().numpy(), allow_pickle=False)
        for sample_id, counts_for_sample in zip(ids, counts, strict=True):
            group = groups[sample_id]
            totals += counts_for_sample
            by_group[group] += counts_for_sample
            rows.append({"sample_id": sample_id, "geographic_group": group, **metrics(counts_for_sample)})
    group_rows = [{"geographic_group": group, **metrics(counts)} for group, counts in sorted(by_group.items())]
    scores = metrics(totals)
    defined = [row["iou_water"] for row in group_rows if row["iou_water"] is not None]
    scores["iou_water_group_mean"] = sum(defined) / len(defined) if defined else None
    scores["groups_with_defined_water_iou"] = len(defined)
    return scores, rows, group_rows


def overfit_check(root, training, device, seed):
    chosen = set(training_samples(training, 4))
    rows = [row for row in training if row["sample_id"] in chosen]
    model = build_model(True, seed, device)
    loader = make_loader(root, rows, 1, 0, device)
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=1e-3)

    def losses(update):
        total = 0.0
        model.train(update)
        with torch.set_grad_enabled(update):
            for data in loader:
                image, mask, _ = batch_to_device(data, device)
                loss = segmentation_loss(model(image), mask)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Loss non finita nella prova su quattro campioni")
                total += loss.item()
                if update:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
        return total / len(rows)

    before = losses(False)
    for _ in range(10):
        losses(True)
    after = losses(False)
    print(f"Controllo su 4 ritagli: loss {before:.4f} → {after:.4f}", flush=True)
    if after > before * 0.9:
        raise RuntimeError("La loss non è calata almeno del 10% nella prova su quattro campioni.")
    return {"sample_ids": sorted(chosen), "initial_loss": before, "final_loss": after}


def save_checkpoint(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def run_experiment(
    name, root, train, val, args, device, dtype, workers, *,
    loss_kind="dice", deadline=None,
):
    folder = args.output_dir / name
    folder.mkdir(exist_ok=True)
    last_path = folder / "last.pt"
    best_path = folder / "best.pt"
    if name == UNET_RUN:
        torch.manual_seed(args.seed)
        model = UNetWaterSegmentation().to(device)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad), lr=UNET_LR,
        )
        loss_fn = unet_loss(loss_kind, device)
    else:
        model = build_model(name == "frozen", args.seed, device)
        optimizer = make_optimizer(model)
        loss_fn = segmentation_loss
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    steps = math.ceil(len(train) / EFFECTIVE_BATCH) * args.epochs
    warmup = max(1, math.ceil(0.05 * steps))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    history = []
    best_score = -1.0
    best_epoch = 0
    if last_path.is_file():
        # AdamW can keep references to CPU tensors in the loaded optimizer state.
        state = torch.load(last_path, map_location="cpu", weights_only=True, mmap=os.name != "nt")
        model.restore_trainable_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_score, best_epoch = state["best_score"], state["best_epoch"]
        del state
        print(f"{name}: riprendo dopo l'epoca {len(history)}", flush=True)
    val_loader = make_loader(root, val, args.batch, workers, device)
    groups = {row["sample_id"]: row["geographic_group"] for row in val}

    for epoch in range(len(history) + 1, args.epochs + 1):
        if best_epoch and epoch - 1 - best_epoch >= args.patience:
            break
        if deadline is not None and perf_counter() >= deadline:
            return None
        print(f"{name} · epoca {epoch}/{args.epochs}", flush=True)
        torch.manual_seed(args.seed + epoch)
        train_loader = make_loader(root, train, args.batch, workers, device, seed=args.seed + epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        train_loss, updates = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, dtype, args.batch, loss_fn,
        )
        scores, sample_scores, group_scores = validate(model, val_loader, device, dtype, groups)
        score = scores["iou_water"]
        if score is None:
            raise RuntimeError("IoU acqua non definita sulla validation")
        seconds = perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        history.append({
            "epoch": epoch, "train_loss": train_loss, "updates": updates, "seconds": seconds,
            "gpu_peak_mib": peak, "encoder_lr": optimizer.param_groups[0]["lr"] if not model.frozen else 0.0,
            "decoder_lr": optimizer.param_groups[-1]["lr"], **scores,
        })
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_checkpoint(best_path, {"model": model.trainable_state(), "epoch": epoch, "validation": scores})
            write_csv(folder / "best_per_sample.csv", sample_scores)
            write_csv(folder / "best_per_group.csv", group_scores)
        save_checkpoint(last_path, {
            "model": model.trainable_state(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_score": best_score, "best_epoch": best_epoch,
        })
        write_csv(folder / "history.csv", history)
        print(f"  loss={train_loss:.4f} · IoU acqua validation={score:.2%} · {seconds:.0f} s", flush=True)
    best = history[best_epoch - 1]
    result = {key: best[key] for key in ("epoch", "iou_water", "miou", "iou_water_group_mean")}
    if deadline is not None:
        result["epochs_completed"] = len(history)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/snowed_geographic_split.csv"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto")
    parser.add_argument("--recipe", choices=("comparison", "unet"), default="comparison")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.workers < 0:
        parser.error("epochs and patience must be positive and workers must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Attiva una GPU nelle impostazioni Kaggle.")
    dtype = None
    if device.type == "cuda" and args.precision == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    rows = read_manifest(args.manifest)
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation"]
    val_ids = {row["sample_id"] for row in val}
    if len(train) < 4 or not val or len({row["sample_id"] for row in train + val}) != len(train) + len(val):
        raise ValueError("Servono split train/validation con ID unici e separati.")
    if {row["geographic_group"] for row in train} & {row["geographic_group"] for row in val}:
        raise ValueError("Train e validation condividono gruppi geografici.")
    workers = args.workers if args.data_root.is_dir() else 0
    print(f"Training: {len(train)} | Validation: {len(val_ids)} | {device} | {dtype or 'float32'}", flush=True)
    config = {
        "version": 1, "size": MODEL_SIZE, "data_root": str(args.data_root.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
        "effective_batch": EFFECTIVE_BATCH, "seed": args.seed, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": str(dtype or "float32"), "workers": workers,
        "packages": {name: version(name) for name in ("torch", "terratorch", "numpy")},
        "checkpoints": weights_metadata(CHECKPOINTS[:1]),
    }
    if args.recipe == "unet":
        config.update(
            recipe="unet", decoder="UNetDecoder", loss="dice_multiclass",
            learning_rate=UNET_LR, lr_schedule="5% warmup then cosine",
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("Configurazione diversa dal run salvato. Usa un'altra cartella per una nuova prova.")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = [
        {"method": name, "epoch": None, "iou_water": iou, "miou": miou, "iou_water_group_mean": grouped}
        for name, iou, miou, grouped in BASELINES
    ] if len(val) == 650 else []
    if args.recipe == "unet" and summary:
        summary.extend(
            {"method": name, "epoch": epoch, "iou_water": iou, "miou": miou, "iou_water_group_mean": grouped}
            for name, epoch, iou, miou, grouped in PREVIOUS_SUPERVISED
        )
    with open_dataset(args.data_root) as root:
        if args.recipe == "unet":
            experiments = (UNET_RUN,)
            print(f"Fine-tuning completo · U-Net · AdamW LR={UNET_LR:g} · Dice", flush=True)
        else:
            experiments = ("frozen", "fine_tuning")
            check = args.output_dir / "overfit_check.json"
            if not check.exists():
                check.write_text(json.dumps(overfit_check(root, train, device, args.seed), indent=2), encoding="utf-8")
        for name in experiments:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            summary.append({"method": name, **run_experiment(name, root, train, val, args, device, dtype, workers)})
            write_csv(args.output_dir / "summary.csv", summary)
    print(f"Confronto completato: {args.output_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
