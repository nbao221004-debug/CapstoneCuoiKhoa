import unicodedata

import pytest

from src.eval import text_metrics as tm


@pytest.mark.parametrize(
    ("reference", "hypothesis", "distance"),
    [("", "", 0), ("abc", "abc", 0), ("abc", "", 3), ("", "ab", 2), ("kitten", "sitting", 3)],
)
def test_edit_distance(reference, hypothesis, distance):
    assert tm.edit_distance(reference, hypothesis) == distance


def test_strip_diacritics_handles_all_vietnamese_marks():
    assert tm.strip_diacritics("Đường đến trường ỐNG ĂN Ư") == "Duong den truong ONG AN U"


def test_nfd_and_nfc_text_score_as_identical():
    nfd = unicodedata.normalize("NFD", "TIẾNG VIỆT")
    result = tm.recognition_metrics([("TIẾNG VIỆT", nfd)])
    assert result["with_diacritics"]["cer"] == 0
    assert result["with_diacritics"]["word_accuracy"] == 1


def test_cer_is_weighted_by_characters_not_samples():
    result = tm.recognition_metrics([("abcd", "abcx"), ("ab", "ab")])["with_diacritics"]
    assert result["cer"] == pytest.approx(1 / 6)
    assert result["word_accuracy"] == 0.5


def test_wer_counts_words():
    result = tm.recognition_metrics([("xin chào bạn", "xin chao bạn")])["with_diacritics"]
    assert result["wer"] == pytest.approx(1 / 3)


def test_diacritic_error_disappears_without_diacritics():
    result = tm.recognition_metrics([("VIỆT", "VIET")])
    assert result["with_diacritics"]["cer"] > 0
    assert result["without_diacritics"]["cer"] == 0


def test_case_is_kept():
    assert tm.recognition_metrics([("ABC", "abc")])["with_diacritics"]["cer"] == 1


def test_empty_input():
    result = tm.recognition_metrics([])
    assert result["samples"] == 0
    assert result["with_diacritics"]["cer"] == 0
