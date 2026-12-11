import os

from src.data import break_links as bl


def test_linked_file_becomes_independent(tmp_path):
    raw = tmp_path / "raw.jpg"
    folder = tmp_path / "images"
    folder.mkdir()
    linked = folder / "a.jpg"
    raw.write_bytes(b"original")
    os.link(raw, linked)

    assert bl.break_links(folder) == {"checked": 1, "replaced": 1}
    linked.write_bytes(b"changed")
    assert raw.read_bytes() == b"original"
    assert raw.stat().st_nlink == 1


def test_plain_file_is_left_alone(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert bl.break_links(tmp_path) == {"checked": 1, "replaced": 0}


def test_nested_folders_are_covered(tmp_path):
    raw = tmp_path / "raw.jpg"
    raw.write_bytes(b"x")
    nested = tmp_path / "images" / "train"
    nested.mkdir(parents=True)
    os.link(raw, nested / "a.jpg")
    assert bl.break_links(tmp_path / "images")["replaced"] == 1
