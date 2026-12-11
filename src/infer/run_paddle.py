"""D0/R2: PP-OCRv5 pre-trained on validation data. Runs in .venv-paddle on CPU.

Images come from data/processed, never data/raw: that folder has EXIF rotation removed,
so polygons stay in the same frame as the ground truth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.infer.common import read_crop_paths, run_items

DETECTION_MODEL = "PP-OCRv5_server_det"
RECOGNITION_MODEL = "latin_PP-OCRv5_mobile_rec"


def result_field(result, name: str):
    """PaddleOCR 3 wraps values under 'res' in the .json form of a result."""
    content = result.json
    return content.get("res", content)[name]


def to_detections(result) -> list[dict]:
    polygons = result_field(result, "dt_polys")
    scores = result_field(result, "dt_scores")
    return [
        {"points": [[float(x), float(y)] for x, y in polygon], "score": float(score)}
        for polygon, score in zip(polygons, scores)
    ]


def run_detection(images: Path, out: Path) -> None:
    from paddleocr import TextDetection

    model = TextDetection(model_name=DETECTION_MODEL, device="cpu")

    def predict(name: str) -> list[dict]:
        return to_detections(next(iter(model.predict(str(images / name), batch_size=1))))

    names = sorted(path.name for path in images.iterdir() if path.suffix.lower() == ".jpg")
    run_items(names, predict, out, DETECTION_MODEL)


def run_recognition(data: Path, out: Path) -> None:
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=RECOGNITION_MODEL, device="cpu")

    def predict(crop: str) -> str:
        result = next(iter(model.predict(str(data / crop), batch_size=1)))
        return str(result_field(result, "rec_text"))

    run_items(read_crop_paths(data / "val_annotation.txt"), predict, out, RECOGNITION_MODEL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["det", "rec"])
    parser.add_argument("--images", type=Path, default=Path("data/processed/yolo_obb/images/val"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.task == "det":
        run_detection(args.images, args.out)
    else:
        run_recognition(args.data, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
