"""Recognition metrics: CER, WER and word accuracy, with and without diacritics."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Sequence


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def strip_diacritics(text: str) -> str:
    """Drop Vietnamese tone and vowel marks. Đ is a separate letter, so map it by hand."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    kept = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return unicodedata.normalize("NFC", kept)


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_item in enumerate(reference, start=1):
        current = [row]
        for column, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def _score(pairs: list[tuple[str, str]]) -> dict[str, float]:
    char_errors = char_total = word_errors = word_total = exact = 0
    for reference, hypothesis in pairs:
        char_errors += edit_distance(reference, hypothesis)
        char_total += len(reference)
        word_errors += edit_distance(reference.split(), hypothesis.split())
        word_total += len(reference.split())
        exact += reference == hypothesis
    return {
        "cer": char_errors / char_total if char_total else 0.0,
        "wer": word_errors / word_total if word_total else 0.0,
        "word_accuracy": exact / len(pairs) if pairs else 0.0,
    }


def recognition_metrics(pairs: Iterable[tuple[str, str]]) -> dict:
    """pairs = (reference, hypothesis). Both are NFC-normalized before scoring."""
    normalized = [(normalize(ref), normalize(hyp)) for ref, hyp in pairs]
    plain = [(strip_diacritics(ref), strip_diacritics(hyp)) for ref, hyp in normalized]
    return {
        "samples": len(normalized),
        "with_diacritics": _score(normalized),
        "without_diacritics": _score(plain),
    }
