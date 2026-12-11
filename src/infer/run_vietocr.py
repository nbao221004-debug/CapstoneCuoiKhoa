"""R0/R1: VietOCR pre-trained on validation crops. Runs in .venv-torch on CPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from src.infer.common import read_crop_paths, run_items

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "vietocr"
CONFIG_FILES = {"vgg_transformer": "vgg-transformer.yml", "vgg_seq2seq": "vgg-seq2seq.yml"}


def load_config(model: str) -> dict:
    """Read the VietOCR config from the repo. The library fetches it from vocr.vn on every
    start, and that site's certificate expired in December 2026, so startup failed."""
    import yaml

    config = yaml.safe_load((CONFIG_DIR / "base.yml").read_text(encoding="utf-8"))
    config.update(yaml.safe_load((CONFIG_DIR / CONFIG_FILES[model]).read_text(encoding="utf-8")))
    return config


def load_predictor(model: str, weights: Path | None = None):
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    config = Cfg(load_config(model))
    config["device"] = "cpu"
    config["cnn"]["pretrained"] = False
    if weights is not None:
        config["weights"] = str(weights)
    return Predictor(config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["vgg_seq2seq", "vgg_transformer"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="fine-tuned weights; default pre-trained")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args(argv)

    predictor = load_predictor(args.model, args.weights)

    def predict(crop: str) -> str:
        with Image.open(args.data / crop) as image:
            return predictor.predict(image.convert("RGB"))

    crops = read_crop_paths(args.data / f"{args.split}_annotation.txt")
    label = "fine-tuned" if args.weights else "pre-trained"
    run_items(crops, predict, args.out, f"VietOCR {args.model} {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
