"""E1: D1 + R3 end to end on validation. Boxes are kept down to a low score, so the final
threshold can be chosen afterwards on validation without running the models again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.infer.common import run_items
from src.infer.pipeline import OcrPipeline, vietocr_recognizer, yolo_detector

LOW_SCORE = 0.2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", default="weights/D1.pt")
    parser.add_argument("--recognizer", default="weights/R3.pth")
    parser.add_argument("--images", type=Path, default=Path("data/processed/yolo_obb/images/val"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    pipeline = OcrPipeline(
        yolo_detector(args.detector), vietocr_recognizer(args.recognizer), LOW_SCORE
    )

    def predict(name: str) -> list[dict]:
        with Image.open(args.images / name) as image:
            return pipeline.run(np.asarray(image.convert("RGB")))

    names = sorted(path.name for path in args.images.iterdir() if path.suffix.lower() == ".jpg")
    run_items(names, predict, args.out, "E1 D1 + R3", save_every=20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
