import json
import os
import unicodedata

import cv2
import numpy as np
import pytest
from PIL import Image

from src.data import prepare_vintext as pv

SIZE = (100, 80)
LINE = "10,20,50,20,50,40,10,40,CHỮ"


def make_dataset(root, labels=None, ids=None):
    ids = ids or {"train_images": [1], "test_image": [2], "unseen_test_images": [3]}
    labels = labels or {}
    (root / "labels").mkdir(parents=True)
    for folder, numbers in ids.items():
        (root / folder).mkdir()
        for number in numbers:
            Image.new("RGB", SIZE, (number, 90, 90)).save(root / folder / f"im{number:04d}.jpg")
            content = labels.get(number, LINE + "\n")
            (root / "labels" / f"gt_{number}.txt").write_bytes(content.encode("utf-8"))


def read_annotation(out, split):
    return (out / "recognition" / f"{split}_annotation.txt").read_text(encoding="utf-8")


def test_normalize_transcript_converts_nfd_to_nfc():
    nfd = unicodedata.normalize("NFD", "TIẾNG VIỆT")
    assert nfd != "TIẾNG VIỆT"
    assert pv.normalize_transcript(f" {nfd} ") == "TIẾNG VIỆT"


def test_yolo_line_is_normalized():
    line = pv.to_yolo_obb_line(((10, 20), (50, 20), (50, 40), (10, 40)), 100, 80)
    assert line == "0 0.100000 0.250000 0.500000 0.250000 0.500000 0.500000 0.100000 0.500000"


def test_yolo_line_clips_points_outside_the_image():
    values = pv.to_yolo_obb_line(((-5, -5), (120, 0), (120, 90), (0, 90)), 100, 80).split()[1:]
    assert all(0.0 <= float(value) <= 1.0 for value in values)


def test_crop_size_uses_longer_edges():
    assert pv.crop_size(((0, 0), (40, 0), (30, 20), (0, 20))) == (40, 22)


def test_perspective_crop_axis_aligned_matches_slice():
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    image[20:40, 10:50] = (255, 0, 0)
    crop = pv.perspective_crop(image, ((10, 20), (50, 20), (50, 40), (10, 40)))
    assert crop.shape == (20, 40, 3)
    assert crop[10, 20].tolist() == [255, 0, 0]


def test_perspective_crop_rectifies_rotated_text_by_label_order():
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    image[10:50, 30:40] = (0, 255, 0)  # top of a rotated word, reading downward
    image[10:50, 40:50] = (0, 0, 255)
    points = ((50, 10), (50, 50), (30, 50), (30, 10))
    crop = pv.perspective_crop(image, points)
    assert crop.shape[:2] == (20, 40)
    assert crop[3, 20][2] > 200  # first edge of the label stays at the top
    assert crop[16, 20][1] > 200


def test_outputs_for_a_small_dataset(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: LINE + "\n1,1,9,1,9,9,1,9,###\n"})
    out = tmp_path / "out"
    result = pv.prepare(tmp_path / "raw", out)

    stats = result["splits"]["train"]
    assert stats["regions"] == 2
    assert stats["regions_ignored"] == 1
    assert stats["detection_regions"] == 2
    assert stats["recognition_crops"] == 1

    yolo = (out / "yolo_obb" / "labels" / "train" / "im0001.txt").read_text().splitlines()
    assert len(yolo) == 2
    assert (out / "yolo_obb" / "images" / "train" / "im0001.jpg").is_file()
    assert read_annotation(out, "train") == "crops/train/im0001_000.jpg\tCHỮ\n"
    assert (out / "recognition" / "crops" / "train" / "im0001_000.jpg").is_file()

    rows = [json.loads(line) for line in (out / "annotations" / "train.jsonl").open(encoding="utf-8")]
    assert rows[0]["width"] == SIZE[0]
    assert [region["ignored"] for region in rows[0]["regions"]] == [False, True]


def test_transcript_with_comma_survives(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: "10,20,50,20,50,40,10,40,LÀM,\n"})
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)
    assert read_annotation(out, "train").endswith("\tLÀM,\n")


def test_recognition_labels_are_nfc(tmp_path):
    nfd = unicodedata.normalize("NFD", "CHỮ")
    make_dataset(tmp_path / "raw", labels={1: f"10,20,50,20,50,40,10,40,{nfd}\n"})
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)
    assert read_annotation(out, "train").endswith("\tCHỮ\n")


def test_invalid_polygon_is_skipped_but_kept_in_ground_truth(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: "0,0,40,40,40,0,0,40,X\n"})
    out = tmp_path / "out"
    stats = pv.prepare(tmp_path / "raw", out)["splits"]["train"]
    assert stats["regions_invalid_polygon_skipped"] == 1
    assert (out / "yolo_obb" / "labels" / "train" / "im0001.txt").read_text() == ""
    assert read_annotation(out, "train") == ""
    row = json.loads((out / "annotations" / "train.jsonl").read_text(encoding="utf-8"))
    assert row["regions"][0]["valid"] is False


def test_tiny_region_is_not_cropped(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: "10,20,11,20,11,21,10,21,X\n"})
    stats = pv.prepare(tmp_path / "raw", tmp_path / "out")["splits"]["train"]
    assert stats["recognition_too_small_skipped"] == 1


def test_malformed_line_is_counted(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: "1,2,3\n" + LINE + "\n"})
    stats = pv.prepare(tmp_path / "raw", tmp_path / "out")["splits"]["train"]
    assert stats["lines_malformed_skipped"] == 1
    assert stats["regions"] == 1


def test_all_crops_of_an_image_stay_in_its_split(tmp_path):
    make_dataset(tmp_path / "raw", labels={2: LINE + "\n" + LINE + "\n"})
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)
    assert sorted(p.name for p in (out / "recognition" / "crops" / "val").iterdir()) == [
        "im0002_000.jpg",
        "im0002_001.jpg",
    ]
    assert "im0002" not in read_annotation(out, "train")


def test_test_split_is_skipped_by_default(tmp_path):
    make_dataset(tmp_path / "raw")
    out = tmp_path / "out"
    result = pv.prepare(tmp_path / "raw", out)
    assert list(result["splits"]) == ["train", "val"]
    assert not (out / "annotations" / "test.jsonl").exists()
    assert not (out / "yolo_obb" / "images" / "test").exists()
    assert not (out / "recognition" / "crops" / "test").exists()


def test_include_test_flag_still_keeps_it_out_of_yaml(tmp_path):
    make_dataset(tmp_path / "raw")
    out = tmp_path / "out"
    assert pv.prepare(tmp_path / "raw", out, include_test=True)["test_included"]
    assert (out / "annotations" / "test.jsonl").is_file()
    yaml_text = (out / "yolo_obb" / "dataset.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "test" not in yaml_text.replace(str(tmp_path.as_posix()), "")


def test_rerun_overwrites_cleanly(tmp_path):
    make_dataset(tmp_path / "raw")
    out = tmp_path / "out"
    first = pv.prepare(tmp_path / "raw", out)
    assert pv.prepare(tmp_path / "raw", out) == first


def test_detection_image_is_a_real_copy(tmp_path):
    source = tmp_path / "a.jpg"
    target = tmp_path / "b.jpg"
    source.write_bytes(b"data")
    pv.copy_image(source, target)
    pv.copy_image(source, target)
    assert target.read_bytes() == b"data"
    target.write_bytes(b"changed")
    assert source.read_bytes() == b"data"


def make_rotated_image(root, orientation=6):
    """Left half red, right half blue, stored 100x50 with an EXIF rotation tag."""
    pixels = np.zeros((50, 100, 3), dtype=np.uint8)
    pixels[:, :50] = (255, 0, 0)
    pixels[:, 50:] = (0, 0, 255)
    exif = Image.Exif()
    exif[pv.EXIF_ORIENTATION_TAG] = orientation
    path = root / "train_images" / "im0001.jpg"
    Image.fromarray(pixels).save(path, exif=exif, quality=100)
    return path


def test_stored_frame_labels_keep_stored_pixels(tmp_path):
    make_dataset(tmp_path / "raw", labels={1: "5,5,40,5,40,40,5,40,X\n"})
    raw = make_rotated_image(tmp_path / "raw")
    before = raw.read_bytes()
    out = tmp_path / "out"
    stats = pv.prepare(tmp_path / "raw", out)["splits"]["train"]
    assert stats["images_with_exif_rotation"] == 1

    row = json.loads((out / "annotations" / "train.jsonl").read_text(encoding="utf-8"))
    assert (row["width"], row["height"]) == (100, 50)
    with Image.open(out / "recognition" / "crops" / "train" / "im0001_000.jpg") as crop:
        assert crop.getpixel((10, 10))[0] > 200
    assert raw.read_bytes() == before


def test_oriented_labels_use_rotated_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "ORIENTED_LABEL_IDS", frozenset({1}))
    make_dataset(tmp_path / "raw", labels={1: "5,5,40,5,40,40,5,40,X\n"})
    make_rotated_image(tmp_path / "raw")
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)

    row = json.loads((out / "annotations" / "train.jsonl").read_text(encoding="utf-8"))
    assert (row["width"], row["height"]) == (50, 100)
    with Image.open(out / "recognition" / "crops" / "train" / "im0001_000.jpg") as crop:
        assert crop.getpixel((10, 10))[0] > 200  # orientation 6 puts the left half on top


@pytest.mark.parametrize("oriented_ids", [frozenset(), frozenset({1})])
def test_detection_image_loads_same_size_in_opencv(tmp_path, monkeypatch, oriented_ids):
    monkeypatch.setattr(pv, "ORIENTED_LABEL_IDS", oriented_ids)
    make_dataset(tmp_path / "raw")
    make_rotated_image(tmp_path / "raw")
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)
    row = json.loads((out / "annotations" / "train.jsonl").read_text(encoding="utf-8"))
    loaded = cv2.imread(str(out / "yolo_obb" / "images" / "train" / "im0001.jpg"))
    assert loaded.shape[:2] == (row["height"], row["width"])


def test_rewriting_old_hard_link_keeps_raw_image_intact(tmp_path):
    make_dataset(tmp_path / "raw")
    raw = make_rotated_image(tmp_path / "raw")
    before = raw.read_bytes()
    out = tmp_path / "out"
    target = out / "yolo_obb" / "images" / "train" / "im0001.jpg"
    target.parent.mkdir(parents=True)
    os.link(raw, target)  # state left by an earlier version of this script
    pv.prepare(tmp_path / "raw", out)
    assert raw.read_bytes() == before
    assert target.read_bytes() != before


def test_orientation_zero_counts_as_no_rotation(tmp_path):
    make_dataset(tmp_path / "raw")
    make_rotated_image(tmp_path / "raw", orientation=0)
    stats = pv.prepare(tmp_path / "raw", tmp_path / "out")["splits"]["train"]
    assert stats["images_with_exif_rotation"] == 0


def test_oriented_table_matches_the_verified_images():
    assert pv.ORIENTED_LABEL_IDS == {35, 102, 844, 1074}


@pytest.mark.parametrize("split", ["train", "val"])
def test_main_writes_report(tmp_path, split):
    make_dataset(tmp_path / "raw")
    report = tmp_path / "report.json"
    code = pv.main(
        ["--root", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), "--report", str(report)]
    )
    assert code == 0
    assert json.loads(report.read_text(encoding="utf-8"))["splits"][split]["images"] == 1


def test_only_test_builds_test_and_keeps_train_and_yaml(tmp_path):
    make_dataset(tmp_path / "raw")
    out = tmp_path / "out"
    pv.prepare(tmp_path / "raw", out)
    yaml_before = (out / "yolo_obb" / "dataset.yaml").read_text(encoding="utf-8")
    train_before = (out / "annotations" / "train.jsonl").stat().st_mtime_ns

    assert pv.main(["--root", str(tmp_path / "raw"), "--out", str(out),
                    "--report", str(tmp_path / "r.json"), "--only-test"]) == 0
    assert (out / "annotations" / "test.jsonl").is_file()
    assert (out / "recognition" / "test_annotation.txt").read_text(encoding="utf-8")
    assert (out / "yolo_obb" / "dataset.yaml").read_text(encoding="utf-8") == yaml_before
    assert (out / "annotations" / "train.jsonl").stat().st_mtime_ns == train_before
