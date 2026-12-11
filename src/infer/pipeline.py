"""Detection then recognition on one RGB image. Shared by evaluation and the API."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image

from src.data.prepare_vintext import MIN_CROP_SIDE, crop_size, perspective_crop
from src.infer.reading_order import order_points

Detector = Callable[[np.ndarray], list[tuple[list, float]]]
Recognizer = Callable[[Image.Image], str]


class OcrPipeline:
    def __init__(self, detect: Detector, recognize: Recognizer, min_score: float = 0.0) -> None:
        self.detect = detect
        self.recognize = recognize
        self.min_score = min_score

    def run(self, rgb: np.ndarray) -> list[dict]:
        regions = []
        for points, score in self.detect(rgb):
            if score < self.min_score:
                continue
            ordered = order_points(points)
            if min(crop_size(ordered)) < MIN_CROP_SIDE:
                continue
            crop = perspective_crop(rgb, ordered)
            regions.append(
                {
                    "points": [[float(x), float(y)] for x, y in ordered],
                    "text": self.recognize(Image.fromarray(crop)),
                    "score": float(score),
                }
            )
        return regions


def yolo_detector(weights: str, image_size: int = 1024, low_score: float = 0.05) -> Detector:
    from ultralytics import YOLO

    model = YOLO(weights)

    def detect(rgb: np.ndarray) -> list[tuple[list, float]]:
        bgr = rgb[:, :, ::-1].copy()  # Ultralytics treats arrays as BGR
        result = model.predict(
            bgr, imgsz=image_size, conf=low_score, max_det=1000, device="cpu", verbose=False
        )[0]
        return list(zip(result.obb.xyxyxyxy.tolist(), result.obb.conf.tolist()))

    return detect


def vietocr_recognizer(weights: str, model_name: str = "vgg_transformer") -> Recognizer:
    from src.infer.run_vietocr import load_predictor

    return load_predictor(model_name, weights).predict
