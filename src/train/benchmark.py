"""Short speed test for D1 and R3 on this computer. Keeps no model and reports an ETA.

yolo   : one epoch on 5% of train, validation off.
vietocr: 40 iterations of vgg_transformer, the better VietOCR baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from src.train.vietocr_setup import (
    apply_training_settings,
    cap_lmdb_map_size,
    eta_hours,
    filter_annotation,
)

TRAIN_IMAGES = 1200
YOLO_EPOCHS = 50
YOLO_FRACTION = 0.05
YOLO_BATCH = 4
YOLO_IMAGE_SIZE = 1024
VIETOCR_BATCH = 32
VIETOCR_ITERS = 40
VIETOCR_EPOCHS = 10


def benchmark_yolo(repo: Path) -> dict:
    from ultralytics import YOLO

    (repo / "weights").mkdir(exist_ok=True)
    model = YOLO(str(repo / "weights" / "yolo11n-obb.pt"))
    times: dict[str, float] = {}
    model.add_callback("on_train_epoch_start", lambda _: times.update(start=time.perf_counter()))
    model.add_callback("on_train_epoch_end", lambda _: times.update(end=time.perf_counter()))
    model.train(
        data=str(repo / "data/processed/yolo_obb/dataset.yaml"),
        imgsz=YOLO_IMAGE_SIZE,
        epochs=1,
        batch=YOLO_BATCH,
        fraction=YOLO_FRACTION,
        device="cpu",
        workers=0,
        val=False,
        plots=False,
        save=False,
        project=str(repo / "runs"),
        name="benchmark",
        exist_ok=True,
    )
    images = TRAIN_IMAGES * YOLO_FRACTION
    seconds_per_image = (times["end"] - times["start"]) / images
    return {
        "model": "yolo11n-obb",
        "image_size": YOLO_IMAGE_SIZE,
        "seconds_per_image": seconds_per_image,
        "epochs": YOLO_EPOCHS,
        "eta_hours_without_validation": eta_hours(seconds_per_image, TRAIN_IMAGES, YOLO_EPOCHS),
    }


def benchmark_vietocr(repo: Path) -> dict:
    import lmdb

    cap_lmdb_map_size(lmdb)
    from vietocr.model.trainer import Trainer
    from vietocr.tool.config import Cfg

    config = Cfg.load_config_from_name("vgg_transformer")
    data_root = repo / "data/processed/recognition"
    filtered = filter_annotation(
        data_root / "train_annotation.txt",
        data_root / "train_annotation_vocab.txt",
        config["vocab"],
    )
    work = repo / "data/processed/vietocr_lmdb"
    work.mkdir(exist_ok=True)
    apply_training_settings(
        config,
        {
            "name": "vintext",
            "data_root": str(data_root),
            "train_annotation": "train_annotation_vocab.txt",
            "batch_size": VIETOCR_BATCH,
            "iters": VIETOCR_ITERS,
            "print_every": 10,
            "valid_every": VIETOCR_ITERS * 2,
            "export": str(work / "benchmark.pth"),
            "checkpoint": str(work / "benchmark_checkpoint.pth"),
            "log": str(work / "benchmark.log"),
        },
    )
    previous = Path.cwd()
    os.chdir(work)  # the trainer writes its LMDB folders into the current directory
    try:
        trainer = Trainer(config, pretrained=True)
        started = time.perf_counter()
        trainer.train()
        seconds_per_iter = (time.perf_counter() - started) / VIETOCR_ITERS
    finally:
        os.chdir(previous)

    iters_per_epoch = filtered["kept"] / VIETOCR_BATCH
    return {
        "model": "vgg_transformer",
        "batch_size": VIETOCR_BATCH,
        "seconds_per_iter": seconds_per_iter,
        "iters_per_epoch": iters_per_epoch,
        "epochs": VIETOCR_EPOCHS,
        "eta_hours_without_validation": eta_hours(
            seconds_per_iter, iters_per_epoch, VIETOCR_EPOCHS
        ),
        "labels": filtered,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["yolo", "vietocr"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    repo = Path.cwd().resolve()
    out = (repo / args.out).resolve()
    result = benchmark_yolo(repo) if args.task == "yolo" else benchmark_vietocr(repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
