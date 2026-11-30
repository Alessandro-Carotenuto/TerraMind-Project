"""Check SNOWED inputs and run a first TerraMind LULC inference on training samples."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import Path as ZipPath

import numpy as np

from .data import MODEL_SIZE, S2L2A_BANDS, SNOWED_SIZE, load_sample, open_dataset, read_manifest, training_samples
from .metrics import confusion, metrics
from .smoke_checks import check_metrics, save_preview, supervised_check


def audit_dataset(dataset: Path | ZipPath, rows: list[dict[str, str]], size: int) -> None:
    """Read every input and mask and check that the dataset matches the manifest."""
    expected = {row["sample_id"] for row in rows}
    if not expected or len(expected) != len(rows):
        raise ValueError("Manifest is empty or contains duplicate sample IDs")
    actual = {entry.name for entry in dataset.iterdir() if entry.name.isdecimal() and entry.is_dir()}
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError(
            f"Dataset differs from the manifest: {len(missing)} missing (e.g. {sorted(missing)[:5]}), "
            f"{len(extra)} extra (e.g. {sorted(extra)[:5]})"
        )

    start = perf_counter()
    print(f"Checking {len(rows)} SNOWED samples and masks", flush=True)
    for index, row in enumerate(rows, start=1):
        load_sample(dataset / row["sample_id"], size=size)
        if index % 500 == 0 or index == len(rows):
            print(f"  {index}/{len(rows)} valid", flush=True)
    print(f"Full input audit passed in {perf_counter() - start:.1f} s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/SNOWED"),
        help="SNOWED sample directory or original SNOWED ZIP archive",
    )
    parser.add_argument("--manifest", type=Path, default=Path("manifests/snowed_geographic_split.csv"))
    parser.add_argument("--size", type=int, choices=(MODEL_SIZE, SNOWED_SIZE), default=MODEL_SIZE)
    parser.add_argument("--samples", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument("--audit-all", action="store_true", help="Check every input listed in the manifest")
    parser.add_argument("--full", action="store_true", help="Run the dataset, inference, metrics, and training checks")
    parser.add_argument("--water-class", type=int, choices=range(10), default=1)
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto",
        help="Use CUDA when available, otherwise CPU (auto)",
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for the decoded LULC arrays")
    args = parser.parse_args()
    if args.full and (args.inputs_only or args.output_dir is None):
        parser.error("--full requires --output-dir and cannot be combined with --inputs-only")
    if args.full:
        check_metrics()

    rows = read_manifest(args.manifest)
    print(f"S2L2A bands: {', '.join(S2L2A_BANDS)}", flush=True)
    with open_dataset(args.data_root) as dataset:
        if args.audit_all or args.full:
            audit_dataset(dataset, rows, args.size)
            if args.inputs_only:
                return
        sample_ids = training_samples(rows, args.samples)
        samples = [(sid, *load_sample(dataset / sid, size=args.size)) for sid in sample_ids]
    for sample_id, image, mask in samples:
        print(
            f"{sample_id}: input={(1, *image.shape)} {image.dtype}, "
            f"DN={image.min():.0f}..{image.max():.0f}, "
            f"mask={mask.shape}, labelled water={mask.mean():.1%}",
            flush=True,
        )
    if args.inputs_only:
        return

    try:
        import torch
        from terratorch.registry import FULL_MODEL_REGISTRY
    except ModuleNotFoundError as error:
        raise SystemExit(f"{error}. Install generation dependencies with pip install -e '.[smoke]'.") from error

    cuda_available = torch.cuda.is_available()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if cuda_available else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not cuda_available:
        raise SystemExit("CUDA is unavailable. Use a GPU runtime or explicitly select --device cpu.")

    seed = 42
    torch.manual_seed(seed)
    print(f"TerraTorch {version('terratorch')}, PyTorch {torch.__version__}, {device}, seed={seed}", flush=True)
    model = FULL_MODEL_REGISTRY.build(
        "terramind_v1_base_generate",
        pretrained=True,
        modalities=["S2L2A"],
        output_modalities=["LULC"],
        img_size=args.size,
        timesteps=10,
        standardize=True,
    ).to(device).eval()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "device": str(device), "size": args.size, "dataset_samples": len(rows),
        "split": "train", "lulc_water_id": args.water_class, "samples": {},
    }
    total = np.zeros(4, dtype=np.int64)
    with torch.inference_mode():
        for sample_id, image, mask in samples:
            tensor = torch.from_numpy(image).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start = perf_counter()
            scores = model({"S2L2A": tensor})["LULC"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = perf_counter() - start

            expected_shape = (1, 10, *mask.shape)
            if tuple(scores.shape) != expected_shape or not bool(torch.isfinite(scores).all()):
                raise RuntimeError(f"{sample_id}: expected finite LULC scores of shape {expected_shape}, got {scores.shape}")
            labels = scores.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            classes = np.unique(labels).tolist()
            peak = None
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device) / 2**20
            memory = f", GPU peak allocated={peak:.0f} MiB" if peak is not None else ""
            print(f"{sample_id}: LULC={labels.shape}, class IDs={classes}, {seconds:.2f} s{memory}", flush=True)
            if args.output_dir is not None:
                np.save(args.output_dir / f"{sample_id}_lulc.npy", labels, allow_pickle=False)
            if args.full:
                predicted = labels == args.water_class
                counts = confusion(predicted, mask)
                total += counts
                report["samples"][sample_id] = {
                    **metrics(counts), "seconds": seconds, "gpu_peak_mib": peak,
                    "lulc_id_fractions": (np.bincount(labels.ravel(), minlength=10) / labels.size).tolist(),
                }
                save_preview(args.output_dir / f"{sample_id}_comparison.png", image, predicted, mask)

    if args.full:
        report["water_metrics"] = metrics(total)
        print(f"IoU acqua sui ritagli di training: {report['water_metrics']['iou_water']}", flush=True)
        report_path = args.output_dir / "smoke_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        del scores, tensor, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, image, mask = samples[0]
        report["supervised"] = {"sample": sample_ids[0], **supervised_check(image, mask, device)}
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Smoke test completati. Rapporto: {report_path}", flush=True)


if __name__ == "__main__":
    main()
