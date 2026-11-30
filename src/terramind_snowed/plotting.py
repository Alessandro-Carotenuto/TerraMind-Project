"""Save comparable water maps for a fixed sample of held-out test areas."""

import random

import numpy as np
from PIL import Image, ImageDraw

from .data import MODEL_SIZE, S2L2A_BANDS, load_sample
from .metrics import confusion, metrics


LOSS_NAMES = {"dice": "Dice", "ce": "Cross-entropy", "ce_dice": "CE / Dice 50-50"}


def pick_examples(rows, count=6):
    # Selection depends only on the split and sample IDs, before reading predictions.
    ordered = sorted(rows, key=lambda row: row["sample_id"])
    random.Random(42).shuffle(ordered)
    groups = set()
    examples = []
    for row in ordered:
        if row["geographic_group"] not in groups:
            groups.add(row["geographic_group"])
            examples.append(row["sample_id"])
            if len(examples) == count:
                break
    return examples


def water_overlay(prediction, reference):
    colors = np.full((*reference.shape, 3), (29, 35, 44), dtype=np.uint8)
    colors[prediction & reference] = (49, 164, 180)
    colors[prediction & ~reference] = (228, 148, 68)
    colors[~prediction & reference] = (213, 81, 115)
    return colors


def comparison_images(output, root, rows, selected, best):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    rgb_indices = [S2L2A_BANDS.index(band) for band in ("B04", "B03", "B02")]
    for sample_id in pick_examples(rows):
        image, mask = load_sample(root / sample_id, size=MODEL_SIZE)
        reference = mask == 1
        rgb = np.clip(image[rgb_indices].transpose(1, 2, 0) / 4000, 0, 1)
        panels = [("Sentinel-2 RGB", (rgb * 255).astype(np.uint8)),
                  ("SNOWED: maschera reale", water_overlay(reference, reference))]
        with np.load(output / "baselines" / "predictions" / f"{sample_id}.npz", allow_pickle=False) as saved:
            predictions = [
                ("TerraMind zero-shot", saved["terramind"]),
                ("NDWI", saved["ndwi"]),
                ("MNDWI", saved["mndwi"]),
            ]
        for loss, row in selected.items():
            path = output / "test" / f"{loss}-{row['seed']}" / f"{sample_id}.npy"
            star = " *" if loss == best["loss"] else ""
            predictions.append((f"{LOSS_NAMES[loss]}{star}", np.load(path, allow_pickle=False)))
        for label, predicted in predictions:
            score = metrics(confusion(predicted, mask))["iou_water"]
            iou = "n.d." if score is None else f"{score:.1%}"
            panels.append((f"{label} | IoU {iou}", water_overlay(predicted, reference)))

        gap, margin, title = 12, 12, 22
        width = 4 * MODEL_SIZE + 3 * gap + 2 * margin
        height = 2 * (MODEL_SIZE + title) + 3 * margin + 36
        canvas = Image.new("RGB", (width, height), "#f5f6f8")
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, margin), f"SNOWED test {sample_id}  |  * Migliore sulla validation", fill="#17212b")
        for index, (label, pixels) in enumerate(panels):
            x = margin + index % 4 * (MODEL_SIZE + gap)
            y = margin + 22 + index // 4 * (MODEL_SIZE + title + gap)
            draw.text((x, y), label, fill="#17212b")
            canvas.paste(Image.fromarray(pixels), (x, y + title))
        legend = (("Acqua corretta", "#31a4b4"), ("Falsa acqua", "#e49444"),
                  ("Acqua mancata", "#d55173"), ("Terra corretta", "#1d232c"))
        for index, (label, color) in enumerate(legend):
            x = margin + index * 155
            y = height - 18
            draw.rectangle((x, y, x + 9, y + 9), fill=color)
            draw.text((x + 15, y - 2), label, fill="#17212b")
        canvas.save(figures / f"comparison-{sample_id}.png")
