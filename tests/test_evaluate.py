import json

from src.eval import baseline_table
from src.eval import evaluate as ev

BOX = [[0, 0], [100, 0], [100, 20], [0, 20]]


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def annotations(path):
    row = {"image": "a.jpg", "regions": [{"points": BOX, "text": "CHỮ", "ignored": False}]}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_detection_cli(tmp_path):
    gt = annotations(tmp_path / "val.jsonl")
    pred = write_json(tmp_path / "p.json", {"meta": {"model": "M"},
                                            "predictions": {"a.jpg": [{"points": BOX}]}})
    out = tmp_path / "r" / "D0.json"
    code = ev.main(["detection", "--gt", str(gt), "--pred", str(pred), "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["metrics"]["detection"]["hmean"] == 1
    assert report["meta"]["model"] == "M"


def test_recognition_counts_missing_predictions_as_empty(tmp_path):
    gt = tmp_path / "val_annotation.txt"
    gt.write_text("c/1.jpg\tAB\nc/2.jpg\tCD\n", encoding="utf-8")
    pred = write_json(tmp_path / "p.json", {"predictions": {"c/1.jpg": "AB"}})
    metrics = ev.evaluate("recognition", gt, pred)["metrics"]
    assert metrics["missing_predictions"] == 1
    assert metrics["with_diacritics"]["word_accuracy"] == 0.5


def test_recognition_label_may_contain_comma_but_not_lose_text(tmp_path):
    gt = tmp_path / "a.txt"
    gt.write_text("c/1.jpg\tLÀM,\n", encoding="utf-8")
    assert ev.read_recognition_labels(gt) == {"c/1.jpg": "LÀM,"}


def test_test_split_is_refused_without_final(tmp_path, capsys):
    gt = annotations(tmp_path / "test.jsonl")
    pred = write_json(tmp_path / "p.json", {"predictions": {}})
    out = tmp_path / "r.json"
    code = ev.main(["detection", "--gt", str(gt), "--pred", str(pred), "--out", str(out)])
    assert code == 2
    assert not out.exists()
    assert "locked" in capsys.readouterr().err


def test_test_split_runs_with_final(tmp_path):
    gt = annotations(tmp_path / "test.jsonl")
    pred = write_json(tmp_path / "p.json", {"predictions": {}})
    args = ["detection", "--gt", str(gt), "--pred", str(pred), "--out", str(tmp_path / "r.json")]
    assert ev.main([*args, "--final"]) == 0


def test_baseline_table(tmp_path):
    write_json(tmp_path / "D0.json", {
        "mode": "detection", "meta": {"model": "PP", "ms_per_item": 812.4},
        "metrics": {"detection": {"precision": 0.5, "recall": 0.25, "hmean": 0.3333}}})
    plain = {"cer": 0.1, "wer": 0.2, "word_accuracy": 0.8}
    write_json(tmp_path / "R0.json", {
        "mode": "recognition", "meta": {"model": "V"},
        "metrics": {"with_diacritics": plain, "without_diacritics": plain}})
    text = baseline_table.build_table(tmp_path)
    assert "| D0 | PP | 50.00 | 25.00 | 33.33 | 812 |" in text
    assert "| R0 | V | 10.00 | 20.00 | 80.00 | 10.00 |  |" in text


def test_min_score_filters_low_boxes(tmp_path):
    gt = annotations(tmp_path / "val.jsonl")
    far = [[300, 300], [340, 300], [340, 320], [300, 320]]
    predictions = {"a.jpg": [{"points": BOX, "score": 0.9}, {"points": far, "score": 0.1}]}
    pred = write_json(tmp_path / "p.json", {"predictions": predictions})
    assert ev.evaluate("detection", gt, pred)["metrics"]["detection"]["precision"] == 0.5
    strict = ev.evaluate("detection", gt, pred, 0.25)["metrics"]
    assert strict["detection"]["precision"] == 1
    assert strict["min_score"] == 0.25


def test_table_shows_end_to_end_score_for_e1(tmp_path):
    write_json(tmp_path / "E1.json", {
        "mode": "e2e", "meta": {"model": "E"},
        "metrics": {"detection": {"precision": 0.9, "recall": 0.9, "hmean": 0.9},
                    "end_to_end": {"precision": 0.5, "recall": 0.5, "hmean": 0.5}}})
    assert "| E1 | E | 50.00 | 50.00 | 50.00 |  |" in baseline_table.build_table(tmp_path)


def test_table_title_names_the_split(tmp_path):
    assert baseline_table.build_table(tmp_path, "test").startswith("# Kết quả trên test")
