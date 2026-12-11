"""D1: fine-tune YOLO11n-obb on VinText. Resumes from the last epoch after a stop.

Validation during training is off: on CPU one pass over 300 images took about 12 minutes
in the speed test. Models are scored afterwards with src.eval.evaluate, on H-mean.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

EPOCHS = 50
IMAGE_SIZE = 1024
BATCH_SIZE = 4


def main() -> int:
    from ultralytics import YOLO

    repo = Path.cwd().resolve()
    run = repo / "runs" / "D1"
    last = run / "weights" / "last.pt"
    if last.is_file():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(repo / "weights" / "yolo11n-obb.pt")).train(
            data=str(repo / "data/processed/yolo_obb/dataset.yaml"),
            imgsz=IMAGE_SIZE,
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            device="cpu",
            workers=0,
            val=False,
            plots=False,
            save_period=5,
            project=str(repo / "runs"),
            name="D1",
            exist_ok=True,
            degrees=5.0,
            scale=0.3,
            fliplr=0.0,  # mirrored text is not text
            flipud=0.0,
        )
    shutil.copyfile(last, repo / "weights" / "D1.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
