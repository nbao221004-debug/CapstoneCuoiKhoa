"""Stdlib-only helpers shared by the model runners, which live in separate environments."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

SAVE_EVERY = 200


def load_partial(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("predictions", {})


def save(path: Path, model: str, predictions: dict, seconds: float, timed_items: int) -> None:
    meta = {"model": model, "items": len(predictions)}
    if timed_items:
        meta["ms_per_item"] = seconds * 1000 / timed_items
    temporary = path.with_suffix(".tmp")
    payload = {"meta": meta, "predictions": predictions}
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def run_items(
    keys: Iterable[str],
    predict: Callable[[str], object],
    out: Path,
    model: str,
    save_every: int = SAVE_EVERY,
) -> dict:
    """Predict item by item and save often, so a long CPU run can resume after a stop."""
    out.parent.mkdir(parents=True, exist_ok=True)
    predictions = load_partial(out)
    todo = [key for key in keys if key not in predictions]
    seconds = 0.0
    for done, key in enumerate(todo, start=1):
        started = time.perf_counter()
        predictions[key] = predict(key)
        seconds += time.perf_counter() - started
        if done % save_every == 0:
            save(out, model, predictions, seconds, done)
            print(f"{model}: {len(predictions)} done, {len(todo) - done} left", flush=True)
    save(out, model, predictions, seconds, len(todo))
    return predictions


def read_crop_paths(annotation: Path) -> list[str]:
    with annotation.open(encoding="utf-8") as file:
        return [line.split("\t", 1)[0] for line in file if line.strip()]
