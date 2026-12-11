"""Request handling for the OCR API, kept free of FastAPI so it can be tested anywhere."""

from __future__ import annotations

import io
import json
import logging
import os
import statistics
import threading
import time
import uuid
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.infer.pipeline import OcrPipeline

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 2048
# iPhone photos with an HDR gain map are JPEG files that Pillow reports as "MPO".
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}
DEFAULT_SCORE = 0.65
MIN_SCORE, MAX_SCORE = 0.05, 0.95
MODEL_VERSION = os.environ.get("MODEL_VERSION", "E1-D1-R3")

log = logging.getLogger("ocr")


class RequestError(ValueError):
    """A problem with the request itself; carries the HTTP status to return."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def load_image(data: bytes) -> tuple[np.ndarray, float]:
    """Decode, apply phone rotation, shrink large photos. Returns RGB and the scale used."""
    if not data:
        raise RequestError(400, "File ảnh rỗng.")
    if len(data) > MAX_BYTES:
        raise RequestError(413, "Ảnh lớn hơn 10 MB.")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in ALLOWED_FORMATS:
                raise RequestError(415, "Chỉ nhận ảnh JPEG, PNG, WEBP hoặc BMP.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise RequestError(400, "Không đọc được file ảnh.") from error
    scale = min(1.0, MAX_SIDE / max(image.size))
    if scale < 1.0:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image), scale


def parse_score(value: str | float | None) -> float:
    if value is None or value == "":
        return DEFAULT_SCORE
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise RequestError(422, "conf_threshold phải là số.") from error
    if not MIN_SCORE <= score <= MAX_SCORE:
        raise RequestError(422, f"conf_threshold phải trong khoảng {MIN_SCORE}–{MAX_SCORE}.")
    return score


def join_lines(regions: list[dict]) -> str:
    """Group words into lines by vertical position, then read each line left to right."""
    if not regions:
        return ""
    boxes = []
    for region in regions:
        ys = [y for _, y in region["polygon"]]
        xs = [x for x, _ in region["polygon"]]
        boxes.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), region["text"]))
    tolerance = statistics.median(height for _, height, _, _ in boxes) / 2
    lines: list[list[tuple]] = []
    for box in sorted(boxes):
        if lines and abs(box[0] - lines[-1][0][0]) <= tolerance:
            lines[-1].append(box)
        else:
            lines.append([box])
    return "\n".join(" ".join(word for *_, word in sorted(line, key=lambda b: b[2]))
                     for line in lines)


class StepTimer:
    """Wraps a callable and adds up the time spent in it."""

    def __init__(self, function: Callable) -> None:
        self.function = function
        self.seconds = 0.0

    def __call__(self, *args):
        started = time.perf_counter()
        try:
            return self.function(*args)
        finally:
            self.seconds += time.perf_counter() - started


class OcrService:
    def __init__(self, detect: Callable, recognize: Callable) -> None:
        self.detect = detect
        self.recognize = recognize
        self.lock = threading.Lock()  # one image at a time keeps CPU and memory predictable

    @classmethod
    def from_env(cls) -> OcrService:
        from src.infer.pipeline import vietocr_recognizer, yolo_detector

        detector = os.environ.get("OCR_DETECTOR", "weights/D1.pt")
        recognizer = os.environ.get("OCR_RECOGNIZER", "weights/R3.pth")
        return cls(yolo_detector(detector), vietocr_recognizer(recognizer))

    def run(self, data: bytes, conf_threshold=None) -> dict:
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        status = 200
        regions: list[dict] = []
        try:
            score = parse_score(conf_threshold)
            rgb, scale = load_image(data)
            detect, recognize = StepTimer(self.detect), StepTimer(self.recognize)
            with self.lock:
                found = OcrPipeline(detect, recognize, score).run(rgb)
            regions = [
                {
                    "polygon": [[round(x / scale, 1), round(y / scale, 1)] for x, y in r["points"]],
                    "text": r["text"],
                    "det_conf": round(r["score"], 4),
                }
                for r in found
            ]
            return {
                "request_id": request_id,
                "text": join_lines(regions),
                "regions": regions,
                "image_size": [round(rgb.shape[1] / scale), round(rgb.shape[0] / scale)],
                "conf_threshold": score,
                "timing_ms": {
                    "detect": round(detect.seconds * 1000),
                    "recognize": round(recognize.seconds * 1000),
                    "total": round((time.perf_counter() - started) * 1000),
                },
                "model_version": MODEL_VERSION,
            }
        except RequestError as error:
            status = error.status
            raise
        except Exception:
            status = 500
            raise
        finally:
            # One line per request: numbers only, never image content or recognized text.
            log.info(json.dumps({
                "event": "ocr_request",
                "request_id": request_id,
                "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000),
                "regions": len(regions),
                "bytes": len(data),
            }))
