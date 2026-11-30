"""Pixel counts and segmentation metrics shared by all experiment stages."""

import numpy as np


def confusion(predicted, mask):
    valid = mask != 255
    water = mask == 1
    return np.array([
        np.count_nonzero(valid & predicted & water),
        np.count_nonzero(valid & predicted & ~water),
        np.count_nonzero(valid & ~predicted & water),
        np.count_nonzero(valid & ~predicted & ~water),
    ], dtype=np.int64)


def metrics(counts):
    tp, fp, fn, tn = map(int, counts)

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    iou_water = ratio(tp, tp + fp + fn)
    iou_land = ratio(tn, tn + fp + fn)
    defined_ious = [score for score in (iou_water, iou_land) if score is not None]
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "iou_water": iou_water, "iou_land": iou_land,
        "miou": sum(defined_ious) / len(defined_ious) if defined_ious else None,
        "precision_water": ratio(tp, tp + fp), "recall_water": ratio(tp, tp + fn),
        "f1_water": ratio(2 * tp, 2 * tp + fp + fn),
    }
