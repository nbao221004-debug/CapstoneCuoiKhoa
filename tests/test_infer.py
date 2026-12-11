import json

import pytest

from src.infer import common, run_paddle, run_yolo


class FakeResult:
    def __init__(self, content):
        self.json = content


def test_run_items_saves_predictions_and_timing(tmp_path):
    out = tmp_path / "sub" / "p.json"
    common.run_items(["a", "b"], str.upper, out, "M")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["predictions"] == {"a": "A", "b": "B"}
    assert payload["meta"]["model"] == "M"
    assert payload["meta"]["items"] == 2
    assert "ms_per_item" in payload["meta"]


def test_run_items_resumes_after_interruption(tmp_path):
    out = tmp_path / "p.json"
    calls = []

    def fails_on_b(key):
        calls.append(key)
        if key == "b" and calls.count("b") == 1:
            raise RuntimeError("stopped")
        return key.upper()

    with pytest.raises(RuntimeError):
        common.run_items(["a", "b", "c"], fails_on_b, out, "M", save_every=1)
    common.run_items(["a", "b", "c"], fails_on_b, out, "M", save_every=1)
    assert calls == ["a", "b", "b", "c"]
    assert json.loads(out.read_text(encoding="utf-8"))["predictions"]["c"] == "C"


def test_read_crop_paths(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("c/1.jpg\tAB\nc/2.jpg\tLÀM,\n", encoding="utf-8")
    assert common.read_crop_paths(path) == ["c/1.jpg", "c/2.jpg"]


def test_paddle_result_with_res_wrapper():
    result = FakeResult({"res": {"dt_polys": [[[1, 2], [3, 2], [3, 4], [1, 4]]],
                                 "dt_scores": [0.9]}})
    assert run_paddle.to_detections(result) == [
        {"points": [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]], "score": 0.9}
    ]


def test_paddle_result_without_wrapper():
    assert run_paddle.result_field(FakeResult({"rec_text": "X"}), "rec_text") == "X"


def test_yolo_to_detections():
    polygons = [[[1, 2], [3, 2], [3, 4], [1, 4]]]
    assert run_yolo.to_detections(polygons, [0.5]) == [
        {"points": [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]], "score": 0.5}
    ]
