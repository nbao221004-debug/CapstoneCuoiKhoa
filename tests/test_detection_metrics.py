import pytest

from src.eval import detection_metrics as dm

BOX = [[0, 0], [100, 0], [100, 20], [0, 20]]
FAR = [[300, 300], [340, 300], [340, 320], [300, 320]]


def shifted(points, dx):
    return [[x + dx, y] for x, y in points]


def gt(points=BOX, text="CHỮ", **extra):
    return {"points": points, "text": text, "ignored": text == "###", "valid": True, **extra}


def test_iou_identical_and_disjoint():
    assert dm.polygon_iou(BOX, BOX) == pytest.approx(1)
    assert dm.polygon_iou(BOX, FAR) == 0


def test_iou_half_overlap():
    assert dm.polygon_iou(BOX, shifted(BOX, 50)) == pytest.approx(1 / 3, abs=0.02)


def test_iou_rotated_square_inside_square():
    square = [[0, 0], [100, 0], [100, 100], [0, 100]]
    diamond = [[50, 0], [100, 50], [50, 100], [0, 50]]
    assert dm.polygon_iou(square, diamond) == pytest.approx(0.5, abs=0.02)


def test_iou_accepts_polygons_with_more_points():
    many = [[0, 0], [50, 0], [100, 0], [100, 20], [50, 20], [0, 20]]
    assert dm.polygon_iou(BOX, many) == pytest.approx(1)


def test_iou_on_tiny_regions_is_stable():
    tiny = [[10, 10], [14, 10], [14, 13], [10, 13]]
    assert dm.polygon_iou(tiny, tiny) == pytest.approx(1)


def test_perfect_prediction():
    result = dm.match_image([gt()], [{"points": BOX, "text": "CHỮ"}])
    assert result == {"gt": 1, "pred": 1, "matched": 1, "text_matched": 1}


def test_low_iou_is_not_a_match():
    assert dm.match_image([gt()], [{"points": shifted(BOX, 50)}])["matched"] == 0


def test_iou_at_threshold_is_a_match_above_and_not_below():
    assert dm.match_image([gt()], [{"points": shifted(BOX, 30)}])["matched"] == 1
    assert dm.match_image([gt()], [{"points": shifted(BOX, 40)}])["matched"] == 0


def test_two_predictions_on_one_region_give_one_match_and_one_false_positive():
    predictions = [{"points": BOX}, {"points": shifted(BOX, 5)}]
    result = dm.match_image([gt()], predictions)
    assert result["matched"] == 1
    assert result["pred"] == 2


def test_best_iou_wins_the_match():
    predictions = [{"points": shifted(BOX, 20), "text": "SAI"}, {"points": BOX, "text": "CHỮ"}]
    assert dm.match_image([gt()], predictions)["text_matched"] == 1


def test_prediction_on_dont_care_region_is_not_penalized():
    result = dm.match_image([gt(), gt(points=FAR, text="###")], [{"points": BOX}, {"points": FAR}])
    assert result["gt"] == 1
    assert result["pred"] == 1


def test_empty_transcript_and_invalid_polygon_are_dont_care():
    assert not dm.is_scored(gt(text=""))
    assert not dm.is_scored(gt(valid=False))
    assert dm.is_scored(gt())


def test_missing_dont_care_region_is_not_a_miss():
    assert dm.match_image([gt(text="###")], [])["gt"] == 0


def test_false_positive_elsewhere_counts():
    assert dm.match_image([gt()], [{"points": BOX}, {"points": FAR}])["pred"] == 2


def test_end_to_end_needs_exact_text():
    result = dm.match_image([gt(text="VIỆT")], [{"points": BOX, "text": "VIET"}])
    assert result["matched"] == 1
    assert result["text_matched"] == 0


def test_score_dataset_hmean():
    rows = [
        {"image": "a.jpg", "regions": [gt(), gt(points=FAR)]},
        {"image": "b.jpg", "regions": [gt()]},
    ]
    predictions = {"a.jpg": [{"points": BOX, "text": "CHỮ"}]}
    result = dm.score_dataset(rows, predictions)
    assert result["detection"]["precision"] == 1
    assert result["detection"]["recall"] == pytest.approx(1 / 3)
    assert result["detection"]["hmean"] == pytest.approx(0.5)


def test_no_prediction_gives_zero_not_a_crash():
    result = dm.score_dataset([{"image": "a.jpg", "regions": [gt()]}], {})
    assert result["detection"]["hmean"] == 0
