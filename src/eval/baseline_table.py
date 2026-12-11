"""Collect result JSON files into one Markdown table. E1 rows show end-to-end scores."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _percent(value: float) -> str:
    return f"{value * 100:.2f}"


def _latency(meta: dict) -> str:
    return f"{meta['ms_per_item']:.0f}" if "ms_per_item" in meta else ""


def build_table(folder: Path, split: str = "validation") -> str:
    detection = ["| Mã | Model | Precision % | Recall % | H-mean % | ms/ảnh (CPU) |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"]
    recognition = ["| Mã | Model | CER % | WER % | Đúng cả từ % | CER bỏ dấu % | ms/crop (CPU) |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        meta, metrics = report["meta"], report["metrics"]
        name = meta.get("model", "")
        if report["mode"] == "recognition":
            full, plain = metrics["with_diacritics"], metrics["without_diacritics"]
            recognition.append(
                f"| {path.stem} | {name} | {_percent(full['cer'])} | {_percent(full['wer'])} "
                f"| {_percent(full['word_accuracy'])} | {_percent(plain['cer'])} "
                f"| {_latency(meta)} |"
            )
        else:
            score = metrics["end_to_end" if report["mode"] == "e2e" else "detection"]
            detection.append(
                f"| {path.stem} | {name} | {_percent(score['precision'])} "
                f"| {_percent(score['recall'])} | {_percent(score['hmean'])} "
                f"| {_latency(meta)} |"
            )
    return "\n".join([f"# Kết quả trên {split}", "", *detection, "", *recognition, ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("reports/baseline"))
    parser.add_argument("--out", type=Path, default=Path("reports/baseline_summary.md"))
    parser.add_argument("--split", default="validation")
    args = parser.parse_args(argv)
    text = build_table(args.dir, args.split)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
