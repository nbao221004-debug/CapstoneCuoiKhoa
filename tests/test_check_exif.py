import json

from PIL import Image

from src.data import check_exif as ce


def save_image(path, size, orientation=None):
    exif = Image.Exif()
    if orientation is not None:
        exif[ce.EXIF_ORIENTATION_TAG] = orientation
    Image.new("RGB", size, (10, 20, 30)).save(path, exif=exif)


def make_dataset(root):
    for folder in ("labels", "train_images", "test_image", "unseen_test_images"):
        (root / folder).mkdir(parents=True)
    save_image(root / "train_images" / "im0001.jpg", (100, 50), orientation=6)
    (root / "labels" / "gt_1.txt").write_text("1,1,40,1,40,90,1,90,X\n", encoding="utf-8")
    save_image(root / "train_images" / "im0002.jpg", (100, 50))
    (root / "labels" / "gt_2.txt").write_text("1,1,40,1,40,40,1,40,X\n", encoding="utf-8")
    save_image(root / "unseen_test_images" / "im0003.jpg", (100, 50), orientation=6)
    (root / "labels" / "gt_3.txt").write_text("1,1,90,1,90,40,1,40,###\n", encoding="utf-8")


def test_label_extent_handles_commas_and_bad_lines(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,2,30,2,30,40,1,40,A,B\nbad\n", encoding="utf-8")
    assert ce.label_extent(path) == (30, 40)


def test_rotated_labels_are_detected(tmp_path):
    make_dataset(tmp_path / "raw")
    rows = ce.check(tmp_path / "raw", tmp_path / "debug")["splits"]["train"]
    assert len(rows) == 1
    assert rows[0]["oriented_size"] == [50, 100]
    assert rows[0]["fits_oriented"]
    assert not rows[0]["fits_stored"]


def test_stored_labels_are_detected(tmp_path):
    make_dataset(tmp_path / "raw")
    row = ce.check(tmp_path / "raw", tmp_path / "debug")["splits"]["test"][0]
    assert row["fits_stored"]
    assert not row["fits_oriented"]


def test_only_train_and_val_images_are_copied(tmp_path):
    make_dataset(tmp_path / "raw")
    debug = tmp_path / "debug"
    ce.check(tmp_path / "raw", debug)
    assert [path.name for path in debug.iterdir()] == ["im0001.jpg"]
    assert (debug / "im0001.jpg").stat().st_nlink == 1


def test_main_writes_report(tmp_path):
    make_dataset(tmp_path / "raw")
    report = tmp_path / "exif.json"
    args = ["--root", str(tmp_path / "raw"), "--debug-dir", str(tmp_path / "d"), "--report", str(report)]
    assert ce.main(args) == 0
    assert len(json.loads(report.read_text(encoding="utf-8"))["splits"]["val"]) == 0
