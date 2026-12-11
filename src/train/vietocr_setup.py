"""VietOCR training setup. Stdlib-only, so it can be tested without the training stack.

Three library defaults fail on this project and are handled here:
- labels with a character outside the model vocabulary raise KeyError during training;
- createDataset asks LMDB for a 1 TB map, and on Windows the file takes that size;
- DataLoader workers cannot pickle the open LMDB handle on Windows.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path

LMDB_MAP_LIMIT = 4 * 1024**3


def filter_annotation(source: Path, target: Path, vocab: str) -> dict:
    """Keep only labels the model can encode. Dropped lines are counted per character."""
    allowed = set(vocab)
    kept = 0
    dropped = 0
    unknown: Counter[str] = Counter()
    with source.open(encoding="utf-8") as reader, target.open(
        "w", encoding="utf-8", newline="\n"
    ) as writer:
        for line in reader:
            text = line.rstrip("\n").split("\t", 1)[1]
            missing = set(text) - allowed
            if missing:
                dropped += 1
                unknown.update(missing)
            else:
                kept += 1
                writer.write(line)
    return {"kept": kept, "dropped": dropped, "unknown_chars": len(unknown)}


def apply_training_settings(config: dict, settings: dict) -> dict:
    """Set dataset, trainer and Windows-safe loader values on a VietOCR config."""
    config["device"] = "cpu"
    config["cnn"]["pretrained"] = False
    config["dataset"].update(
        {
            "name": settings["name"],
            "data_root": settings["data_root"],
            "train_annotation": settings["train_annotation"],
            "valid_annotation": settings.get("valid_annotation"),
        }
    )
    config["trainer"].update(
        {
            "batch_size": settings["batch_size"],
            "iters": settings["iters"],
            "print_every": settings["print_every"],
            "valid_every": settings["valid_every"],
            "export": settings["export"],
            "checkpoint": settings["checkpoint"],
            "log": settings["log"],
        }
    )
    if "metrics" in settings:
        config["trainer"]["metrics"] = settings["metrics"]
    config["dataloader"].update({"num_workers": 0, "pin_memory": False})
    return config


def cap_lmdb_map_size(lmdb_module, limit: int = LMDB_MAP_LIMIT) -> None:
    """Replace lmdb.open so that no database is created with an oversized map."""
    original_open = lmdb_module.open

    def open_with_limit(*args, **kwargs):
        if kwargs.get("map_size", 0) > limit:
            kwargs["map_size"] = limit
        return original_open(*args, **kwargs)

    lmdb_module.open = open_with_limit


class ResumeHooks:
    """Add stop-and-continue to VietOCR's Trainer, which only saves best weights.

    The checkpoint holds the model, optimizer, learning-rate schedule, iteration and best
    accuracy. Its train() restarts best_acc at 0, so saving best weights is guarded here.
    """

    def __init__(
        self,
        trainer,
        checkpoint: Path,
        save: Callable[[dict, str], None],
        load: Callable[[str], dict],
        every: int = 500,
    ) -> None:
        self.trainer = trainer
        self.checkpoint = checkpoint
        self.save = save
        self.load = load
        self.every = every
        self.best = 0.0
        self.last_accuracy = 0.0

        self._step = trainer.step
        self._precision = trainer.precision
        self._save_weights = trainer.save_weights
        trainer.step = self.step
        trainer.precision = self.precision
        trainer.save_weights = self.save_weights

    def step(self, batch):
        loss = self._step(batch)
        if self.trainer.iter % self.every == 0:
            self.save_checkpoint()
        return loss

    def precision(self, sample=None):
        result = self._precision(sample)
        self.last_accuracy = result[0]
        return result

    def save_weights(self, filename):
        if self.last_accuracy > self.best:
            self.best = self.last_accuracy
            self._save_weights(filename)

    def save_checkpoint(self) -> None:
        trainer = self.trainer
        state = {
            "iter": trainer.iter,
            "best": self.best,
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "train_losses": trainer.train_losses,
        }
        temporary = self.checkpoint.with_suffix(".tmp")
        self.save(state, str(temporary))
        os.replace(temporary, self.checkpoint)

    def resume(self) -> bool:
        if not self.checkpoint.is_file():
            return False
        state = self.load(str(self.checkpoint))
        trainer = self.trainer
        trainer.model.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.iter = state["iter"]
        trainer.train_losses = state["train_losses"]
        trainer.num_iters -= state["iter"]
        self.best = state["best"]
        return True


def eta_hours(seconds_per_unit: float, units_per_epoch: float, epochs: int) -> float:
    return seconds_per_unit * units_per_epoch * epochs / 3600
