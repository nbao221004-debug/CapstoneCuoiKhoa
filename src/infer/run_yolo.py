"""D1: YOLO OBB on validation images from data/processed. Runs in .venv-torch on CPU.

Boxes are kept down to a low score, so the threshold can be chosen afterwards on validation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.infer.common import run_items

IMAGE_SIZE = 1024
LOW_SCORE = 0.05
MAX_BOXES = 1000


def to_detections(polygons, scores) -> list[dict]:
    return [
        {"points": [[float(x), float(y)] for x, y in polygon], "score": float(score)}
        for polygon, score in zip(polygons, scores)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("data/processed/yolo_obb/images/val"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))

    def predict(name: str) -> list[dict]:
        result = model.predict(
            str(args.images / name),
            imgsz=IMAGE_SIZE,
            conf=LOW_SCORE,
            max_det=MAX_BOXES,
            device="cpu",
            verbose=False,
        )[0]
        return to_detections(result.obb.xyxyxyxy.tolist(), result.obb.conf.tolist())

    names = sorted(path.name for path in args.images.iterdir() if path.suffix.lower() == ".jpg")
    run_items(names, predict, args.out, "YOLO11n-obb fine-tuned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
