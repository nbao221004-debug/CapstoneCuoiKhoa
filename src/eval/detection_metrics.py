"""Detection and end-to-end metrics on polygons.

A ground-truth region is scored only if its polygon is valid, it is not ###, and its
transcript is not empty. Other regions are "don't care": a prediction sitting on one
counts neither for nor against the model. Matching is greedy and one-to-one, highest
IoU first. A prediction is end-to-end correct when it matches and its NFC text is equal.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from src.eval.text_metrics import normalize

IOU_THRESHOLD = 0.5
MAX_RASTER_SIDE = 512.0
MAX_UPSCALE = 4.0


def _masks(first, second) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize both polygons on one local grid; exact enough and handles concave shapes."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    low = np.minimum(a.min(axis=0), b.min(axis=0))
    side = max(float((np.maximum(a.max(axis=0), b.max(axis=0)) - low).max()), 1.0)
    scale = min(MAX_UPSCALE, MAX_RASTER_SIDE / side)
    size = int(np.ceil(side * scale)) + 2
    masks = []
    for polygon in (a, b):
        mask = np.zeros((size, size), dtype=np.uint8)
        points = np.round((polygon - low) * scale).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
        masks.append(mask.astype(bool))
    return masks[0], masks[1]


def _boxes_overlap(first, second) -> bool:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    return bool(np.all(a.min(axis=0) <= b.max(axis=0)) and np.all(b.min(axis=0) <= a.max(axis=0)))


def polygon_iou(first, second) -> float:
    if not _boxes_overlap(first, second):
        return 0.0
    a, b = _masks(first, second)
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def covered_fraction(prediction, region) -> float:
    """Share of the prediction that lies inside the region."""
    if not _boxes_overlap(prediction, region):
        return 0.0
    a, b = _masks(prediction, region)
    area = np.count_nonzero(a)
    return np.count_nonzero(a & b) / area if area else 0.0


def is_scored(region: dict) -> bool:
    return bool(
        region.get("valid", True)
        and not region.get("ignored", False)
        and normalize(region.get("text", ""))
    )


def match_image(regions: list[dict], predictions: list[dict]) -> dict:
    scored = [region for region in regions if is_scored(region)]
    dont_care = [region for region in regions if not is_scored(region)]

    candidates = []
    for gt_index, region in enumerate(scored):
        for pred_index, prediction in enumerate(predictions):
            iou = polygon_iou(region["points"], prediction["points"])
            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gt_index, pred_index))
    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    text_hits = 0
    for _, gt_index, pred_index in candidates:
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
        expected = normalize(scored[gt_index]["text"])
        text_hits += normalize(predictions[pred_index].get("text", "")) == expected

    ignored_preds = sum(
        pred_index not in matched_pred
        and any(
            covered_fraction(prediction["points"], region["points"]) >= IOU_THRESHOLD
            for region in dont_care
        )
        for pred_index, prediction in enumerate(predictions)
    )
    return {
        "gt": len(scored),
        "pred": len(predictions) - ignored_preds,
        "matched": len(matched_gt),
        "text_matched": text_hits,
    }


def _prf(hits: int, predicted: int, expected: int) -> dict[str, float]:
    precision = hits / predicted if predicted else 0.0
    recall = hits / expected if expected else 0.0
    total = precision + recall
    return {
        "precision": precision,
        "recall": recall,
        "hmean": 2 * precision * recall / total if total else 0.0,
    }


def score_dataset(rows: Iterable[dict], predictions: dict[str, list[dict]]) -> dict:
    gt = pred = matched = text_matched = images = 0
    for row in rows:
        result = match_image(row["regions"], predictions.get(row["image"], []))
        gt += result["gt"]
        pred += result["pred"]
        matched += result["matched"]
        text_matched += result["text_matched"]
        images += 1
    return {
        "images": images,
        "gt_regions": gt,
        "pred_regions": pred,
        "detection": _prf(matched, pred, gt),
        "end_to_end": _prf(text_matched, pred, gt),
    }
