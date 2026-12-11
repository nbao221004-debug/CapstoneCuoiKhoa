"""R3: fine-tune VietOCR vgg_transformer on VinText train crops. Resumes after a stop."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from src.infer.run_vietocr import load_config
from src.train.vietocr_setup import (
    ResumeHooks,
    apply_training_settings,
    cap_lmdb_map_size,
    filter_annotation,
)

MODEL = "vgg_transformer"
BATCH_SIZE = 32
ITERATIONS = 8000  # about 10 epochs of 25,763 crops
VALID_EVERY = 1000
VALID_SAMPLES = 2000
CHECKPOINT_EVERY = 500


def main() -> int:
    import lmdb
    import torch

    cap_lmdb_map_size(lmdb)
    from vietocr.model.trainer import Trainer
    from vietocr.tool.config import Cfg

    repo = Path.cwd().resolve()
    weights = repo / "weights"
    weights.mkdir(exist_ok=True)
    data_root = repo / "data/processed/recognition"
    config = Cfg(load_config(MODEL))
    for split in ("train", "val"):
        counts = filter_annotation(
            data_root / f"{split}_annotation.txt",
            data_root / f"{split}_annotation_vocab.txt",
            config["vocab"],
        )
        print(f"{split}: {counts}", flush=True)

    work = repo / "data/processed/vietocr_lmdb"
    work.mkdir(exist_ok=True)
    apply_training_settings(
        config,
        {
            "name": "vintext",
            "data_root": str(data_root),
            "train_annotation": "train_annotation_vocab.txt",
            "valid_annotation": "val_annotation_vocab.txt",
            "batch_size": BATCH_SIZE,
            "iters": ITERATIONS,
            "print_every": 100,
            "valid_every": VALID_EVERY,
            "metrics": VALID_SAMPLES,
            "export": str(weights / "R3.pth"),
            "checkpoint": str(weights / "R3_unused.pth"),
            "log": str(work / "train.log"),
        },
    )
    os.chdir(work)  # the trainer writes its LMDB folders into the current directory
    trainer = Trainer(config, pretrained=True)
    hooks = ResumeHooks(
        trainer,
        weights / "R3_checkpoint.pth",
        torch.save,
        lambda path: torch.load(path, map_location="cpu", weights_only=False),
        CHECKPOINT_EVERY,
    )
    if hooks.resume():
        print(f"Resumed at iteration {trainer.iter}, best accuracy {hooks.best:.4f}", flush=True)
    trainer.train()
    return 0


if __name__ == "__main__":
    sys.exit(main())
