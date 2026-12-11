"""Score one prediction file. The test split needs --final and your explicit go-ahead.

Prediction file: {"meta": {...}, "predictions": {...}}
  detection / e2e : image name -> [{"points": [[x, y], ...], "text": "..."}]
  recognition     : crop path  -> text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.eval.detection_metrics import score_dataset
from src.eval.text_metrics import recognition_metrics


def is_test_file(path: Path) -> bool:
    return "test" in path.stem.lower()


def read_annotations(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_recognition_labels(path: Path) -> dict[str, str]:
    labels = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            crop, text = line.rstrip("\n").split("\t", 1)
            labels[crop] = text
    return labels


def filter_by_score(predictions: dict, min_score: float) -> dict:
    return {
        image: [box for box in boxes if box.get("score", 1.0) >= min_score]
        for image, boxes in predictions.items()
    }


def evaluate(mode: str, gt_path: Path, pred_path: Path, min_score: float = 0.0) -> dict:
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    predictions = payload["predictions"]
    if mode == "recognition":
        labels = read_recognition_labels(gt_path)
        missing = [crop for crop in labels if crop not in predictions]
        pairs = [(text, predictions.get(crop, "")) for crop, text in labels.items()]
        result = recognition_metrics(pairs)
        result["missing_predictions"] = len(missing)
    else:
        filtered = filter_by_score(predictions, min_score)
        result = score_dataset(read_annotations(gt_path), filtered)
        result["min_score"] = min_score
    return {"mode": mode, "meta": payload.get("meta", {}), "metrics": result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["detection", "e2e", "recognition"])
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--final", action="store_true", help="allow the locked test split")
    args = parser.parse_args(argv)

    if is_test_file(args.gt) and not args.final:
        print("Refused: the test split is locked until the final run (--final).", file=sys.stderr)
        return 2
    result = evaluate(args.mode, args.gt, args.pred, args.min_score)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
