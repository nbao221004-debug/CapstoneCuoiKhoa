import json
import unicodedata

import pytest
from PIL import Image

from src.data import validate_vintext as vv

GOOD_LINE = "10,10,50,10,50,30,10,30,CHỮ"


@pytest.fixture
def small_expected(monkeypatch):
    monkeypatch.setattr(vv, "EXPECTED_IMAGES", {"train": 2, "val": 1, "test": 1})
    monkeypatch.setattr(vv, "EXPECTED_REGIONS", 4)


def make_dataset(root, ids=None, label_text=None):
    """Build a tiny VinText layout. Each image gets unique pixels."""
    ids = ids or {"train_images": [1, 2], "test_image": [3], "unseen_test_images": [4]}
    label_text = label_text or {}
    (root / "labels").mkdir(parents=True)
    for folder, numbers in ids.items():
        (root / folder).mkdir()
        for number in numbers:
            Image.new("RGB", (100, 80), (number, 0, 0)).save(root / folder / f"im{number:04d}.jpg")
            content = label_text.get(number, GOOD_LINE + "\n")
            (root / "labels" / f"gt_{number}.txt").write_bytes(content.encode("utf-8"))


def test_parse_line_reads_points_and_transcript():
    region = vv.parse_line(GOOD_LINE)
    assert region.points == ((10, 10), (50, 10), (50, 30), (10, 30))
    assert region.transcript == "CHỮ"
    assert not region.ignored


def test_parse_line_keeps_commas_inside_transcript():
    assert vv.parse_line("1,1,9,1,9,9,1,9,LÀM,").transcript == "LÀM,"
    assert vv.parse_line("1,1,9,1,9,9,1,9,1,000,000").transcript == "1,000,000"


def test_parse_line_marks_ignored_region():
    assert vv.parse_line("1,1,9,1,9,9,1,9,###").ignored


@pytest.mark.parametrize("line", ["1,2,3", "a,1,9,1,9,9,1,9,X", "1.5,1,9,1,9,9,1,9,X"])
def test_parse_line_rejects_bad_lines(line):
    with pytest.raises(ValueError):
        vv.parse_line(line)


def test_polygon_area():
    assert vv.polygon_area(((0, 0), (4, 0), (4, 3), (0, 3))) == 12
    assert vv.polygon_area(((0, 0), (4, 0), (8, 0), (2, 0))) == 0


def test_is_self_intersecting():
    assert not vv.is_self_intersecting(((0, 0), (4, 0), (4, 4), (0, 4)))
    assert vv.is_self_intersecting(((0, 0), (4, 4), (4, 0), (0, 4)))


def test_out_of_bounds_allows_the_image_edge():
    assert not vv.out_of_bounds(((0, 0), (100, 0), (100, 80), (0, 80)), 100, 80)
    assert vv.out_of_bounds(((-1, 0), (10, 0), (10, 10), (0, 10)), 100, 80)
    assert vv.out_of_bounds(((0, 0), (101, 0), (101, 10), (0, 10)), 100, 80)


def test_clean_dataset_passes(tmp_path, small_expected):
    make_dataset(tmp_path)
    result = vv.validate(tmp_path)
    assert result["passed"]
    assert result["errors"] == {}
    assert result["warnings"] == {}
    assert result["totals"]["images"] == 4
    assert result["totals"]["regions"] == 4


def test_splits_map_folders_to_val_and_locked_test(tmp_path, small_expected):
    make_dataset(tmp_path)
    splits = vv.validate(tmp_path)["splits"]
    assert splits["val"]["folder"] == "test_image"
    assert splits["val"]["id_range"] == [3, 3]
    assert splits["test"]["folder"] == "unseen_test_images"
    assert splits["test"]["id_range"] == [4, 4]


def test_ignored_regions_are_counted(tmp_path, small_expected):
    make_dataset(tmp_path, label_text={1: GOOD_LINE + "\n1,1,9,1,9,9,1,9,###\n"})
    totals = vv.validate(tmp_path)["totals"]
    assert totals["regions"] == 5
    assert totals["regions_ignored"] == 1


def test_missing_label_fails(tmp_path, small_expected):
    make_dataset(tmp_path)
    (tmp_path / "labels" / "gt_2.txt").unlink()
    result = vv.validate(tmp_path)
    assert not result["passed"]
    assert result["errors"]["image_without_label"] == 1


def test_label_without_image_fails(tmp_path, small_expected):
    make_dataset(tmp_path)
    (tmp_path / "labels" / "gt_9.txt").write_text(GOOD_LINE, encoding="utf-8")
    assert vv.validate(tmp_path)["errors"]["label_without_image"] == 1


def test_wrong_split_size_fails(tmp_path, small_expected):
    make_dataset(tmp_path)
    (tmp_path / "train_images" / "im0002.jpg").unlink()
    assert vv.validate(tmp_path)["errors"]["split_count_mismatch"] == 1


def test_image_id_in_two_splits_fails(tmp_path, small_expected):
    make_dataset(tmp_path, ids={"train_images": [1, 2], "test_image": [2], "unseen_test_images": [4]})
    assert vv.validate(tmp_path)["errors"]["image_id_in_two_splits"] == 1


def test_malformed_line_fails(tmp_path, small_expected):
    make_dataset(tmp_path, label_text={1: "1,2,3\n"})
    result = vv.validate(tmp_path)
    assert result["errors"]["malformed_line"] == 1
    assert result["examples"]["malformed_line"] == ["gt_1.txt:1"]


def test_corrupt_image_fails(tmp_path, small_expected):
    make_dataset(tmp_path)
    (tmp_path / "train_images" / "im0001.jpg").write_bytes(b"not an image")
    assert vv.validate(tmp_path)["errors"]["unreadable_image"] == 1


def test_undecodable_label_fails(tmp_path, small_expected):
    make_dataset(tmp_path)
    (tmp_path / "labels" / "gt_1.txt").write_bytes(b"1,1,9,1,9,9,1,9,\xff\xfe\n")
    assert vv.validate(tmp_path)["errors"]["undecodable_label"] == 1


def test_non_nfc_transcript_warns(tmp_path, small_expected):
    nfd = unicodedata.normalize("NFD", "CHỮ")
    make_dataset(tmp_path, label_text={1: f"10,10,50,10,50,30,10,30,{nfd}\n"})
    result = vv.validate(tmp_path)
    assert result["passed"]
    assert result["warnings"]["transcript_not_nfc"] == 1


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("90,70,120,70,120,90,90,90,X", "polygon_out_of_bounds"),
        ("10,10,20,10,30,10,40,10,X", "zero_area_polygon"),
        ("0,0,40,40,40,0,0,40,X", "self_intersecting_polygon"),
        ("10,10,50,10,50,30,10,30,", "empty_transcript"),
    ],
)
def test_geometry_and_text_warnings(tmp_path, small_expected, line, kind):
    make_dataset(tmp_path, label_text={1: line + "\n"})
    assert vv.validate(tmp_path)["warnings"][kind] == 1


def test_empty_label_warns(tmp_path, small_expected):
    make_dataset(tmp_path, label_text={1: "\n"})
    assert vv.validate(tmp_path)["warnings"]["label_with_no_region"] == 1


def test_duplicate_across_splits_warns(tmp_path, small_expected):
    make_dataset(tmp_path)
    source = (tmp_path / "train_images" / "im0001.jpg").read_bytes()
    (tmp_path / "test_image" / "im0003.jpg").write_bytes(source)
    assert vv.validate(tmp_path)["warnings"]["duplicate_across_splits"] == 1


def test_missing_folders_fail(tmp_path, small_expected):
    result = vv.validate(tmp_path)
    assert not result["passed"]
    assert result["totals"]["images"] == 0


def test_region_total_warns_when_it_differs_from_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(vv, "EXPECTED_IMAGES", {"train": 2, "val": 1, "test": 1})
    make_dataset(tmp_path)
    assert vv.validate(tmp_path)["warnings"]["regions_differ_from_paper"] == 4 - 56084


def test_report_never_contains_transcripts(tmp_path, small_expected):
    secret = "BÍMẬT"
    make_dataset(tmp_path, label_text={4: f"90,70,120,70,120,90,90,90,{secret}\n"})
    out = tmp_path / "out" / "report.json"
    assert vv.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert secret not in text
    assert json.loads(text)["warnings"]["polygon_out_of_bounds"] == 1


def test_main_returns_nonzero_on_errors(tmp_path, small_expected):
    out = tmp_path / "report.json"
    assert vv.main(["--root", str(tmp_path), "--out", str(out)]) == 1
