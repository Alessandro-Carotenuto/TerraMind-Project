"""Compare the three untrained baselines on the selected geographic split."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .checkpoints import weights_metadata
from .data import MODEL_SIZE, S2L2A_BANDS, SNOWED_SIZE, load_sample, open_dataset, read_manifest
from .metrics import confusion, metrics
from .run_io import write_csv


METHODS = ("terramind", "ndwi", "mndwi")
STEPS = 10


def spectral_water(green, infrared):
    denominator = green + infrared
    index = np.divide(green - infrared, denominator, out=np.zeros_like(green), where=denominator > 0)
    return index > 0


def evaluate_baselines(
    data_root, manifest, output_dir, *, split="validation", device="auto", seed=42,
    water_class=1, deadline=None,
):
    """Run, or resume, the spectral and pretrained TerraMind baselines."""
    import torch
    from terratorch.registry import FULL_MODEL_REGISTRY

    rows = [row for row in read_manifest(manifest) if row["split"] == split]
    groups = sorted({row["geographic_group"] for row in rows})
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("The selected split must contain unique sample IDs")
    cuda = torch.cuda.is_available()
    device = torch.device(("cuda" if cuda else "cpu") if device == "auto" else device)
    if device.type == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable")
    crop = slice((SNOWED_SIZE - MODEL_SIZE) // 2, (SNOWED_SIZE + MODEL_SIZE) // 2)
    green, nir, swir = (S2L2A_BANDS.index(name) for name in ("B03", "B08", "B11"))
    print("Verifico i checkpoint TerraMind Base e tokenizer LULC", flush=True)
    config = {
        "protocol": 1, "split": split, "data_root": str(data_root.resolve()),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "samples": len(rows), "groups": len(groups), "size": MODEL_SIZE,
        "crop": [crop.start, crop.stop], "spectral_threshold": 0.0, "lulc_water_id": water_class,
        "seed": seed, "per_sample_seed": "seed + numeric sample ID", "timesteps": STEPS,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "packages": {name: version(name) for name in ("torch", "terratorch", "diffusers", "transformers", "numpy")},
        "checkpoints": weights_metadata(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_config.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != config:
            raise ValueError("La configurazione precedente è diversa. Scegli una nuova cartella di output.")
    else:
        manifest_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)

    print(f"{split}: {len(rows)} campioni, {len(groups)} gruppi, {device}", flush=True)
    model = None
    totals = {method: np.zeros(4, dtype=np.int64) for method in METHODS}
    by_group = {(group, method): np.zeros(4, dtype=np.int64) for group in groups for method in METHODS}
    sample_scores = []
    resumed = 0
    start = perf_counter()

    with open_dataset(data_root) as dataset, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            if deadline is not None and perf_counter() >= deadline:
                return None
            sample_id, group = row["sample_id"], row["geographic_group"]
            image, mask = load_sample(dataset / sample_id, size=MODEL_SIZE)
            path = prediction_dir / f"{sample_id}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    lulc = saved["lulc"]
                    predictions = {key: saved[key].astype(bool) for key in METHODS}
                resumed += 1
            else:
                if model is None:
                    print("Carico TerraMind Base e tokenizer LULC", flush=True)
                    model = FULL_MODEL_REGISTRY.build(
                        "terramind_v1_base_generate", pretrained=True, modalities=["S2L2A"],
                        output_modalities=["LULC"], img_size=MODEL_SIZE, timesteps=STEPS, standardize=True,
                    ).to(device).eval()
                torch.manual_seed(seed + int(sample_id))
                tensor = torch.from_numpy(image).unsqueeze(0).to(device)
                scores = model({"S2L2A": tensor})["LULC"]
                if tuple(scores.shape) != (1, 10, *mask.shape) or not bool(torch.isfinite(scores).all()):
                    raise RuntimeError(f"{sample_id}: invalid LULC output shape or values")
                lulc = scores.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
                predictions = {
                    "terramind": lulc == water_class,
                    "ndwi": spectral_water(image[green], image[nir]),
                    "mndwi": spectral_water(image[green], image[swir]),
                }
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, lulc=lulc, **predictions)
                temporary.replace(path)

            if lulc.shape != mask.shape or any(pred.shape != mask.shape for pred in predictions.values()):
                raise ValueError(f"{sample_id}: prediction and SNOWED mask shapes differ")
            for method, predicted in predictions.items():
                counts = confusion(predicted, mask)
                totals[method] += counts
                by_group[(group, method)] += counts
                sample_scores.append({
                    "sample_id": sample_id, "geographic_group": group, "method": method,
                    **metrics(counts),
                    "predicted_no_data": float((lulc == 0).mean()) if method == "terramind" else None,
                    "predicted_cloud": float((lulc == 8).mean()) if method == "terramind" else None,
                })
            if index % 25 == 0 or index == len(rows):
                print(f"{index}/{len(rows)} campioni, {resumed} ripresi, {perf_counter() - start:.0f} s", flush=True)

    group_scores = [
        {"geographic_group": group, "method": method, **metrics(counts)}
        for (group, method), counts in by_group.items()
    ]
    summary = []
    for method, counts in totals.items():
        defined = [row["iou_water"] for row in group_scores
                   if row["method"] == method and row["iou_water"] is not None]
        nodata = [row["predicted_no_data"] for row in sample_scores if row["method"] == method and row["predicted_no_data"] is not None]
        clouds = [row["predicted_cloud"] for row in sample_scores if row["method"] == method and row["predicted_cloud"] is not None]
        summary.append({
            "method": method, **metrics(counts),
            "iou_water_group_mean": sum(defined) / len(defined) if defined else None,
            "groups_with_defined_water_iou": len(defined),
            "predicted_no_data": sum(nodata) / len(nodata) if nodata else None,
            "predicted_cloud": sum(clouds) / len(clouds) if clouds else None,
        })
    write_csv(output_dir / "per_sample.csv", sample_scores)
    write_csv(output_dir / "per_group.csv", group_scores)
    write_csv(output_dir / "summary.csv", summary)
    print(f"Risultati: {output_dir / 'summary.csv'}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/snowed_geographic_split.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--water-class", type=int, choices=range(10), default=1)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args(argv)

    evaluate_baselines(
        args.data_root, args.manifest, args.output_dir,
        split=args.split, device=args.device, seed=args.seed, water_class=args.water_class,
    )


if __name__ == "__main__":
    main()
