import numpy as np
import pytest
from PIL import Image

from src.infer.pipeline import OcrPipeline
from src.infer.reading_order import clockwise, order_points, reading_start

TOP_LEFT_FIRST = [[10, 20], [50, 20], [50, 40], [10, 40]]


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
def test_order_finds_top_left_from_any_start(shift):
    points = TOP_LEFT_FIRST[shift:] + TOP_LEFT_FIRST[:shift]
    assert order_points(points) == [(10, 20), (50, 20), (50, 40), (10, 40)]


def test_counter_clockwise_input_is_reordered():
    assert order_points(list(reversed(TOP_LEFT_FIRST))) == [(10, 20), (50, 20), (50, 40), (10, 40)]


def test_slightly_tilted_box_keeps_its_top_edge():
    tilted = [(50, 20), (52, 40), (12, 44), (10, 24)]
    assert order_points(tilted)[0] == (10, 24)


def test_tall_box_is_not_turned_sideways():
    tall = [(10, 10), (20, 10), (20, 60), (10, 60)]
    assert order_points(tall) == tall
    assert reading_start(tall) == 0


def test_clockwise_keeps_correct_order():
    assert clockwise(TOP_LEFT_FIRST) == TOP_LEFT_FIRST


def striped_image():
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    rgb[20:30, 10:50] = (255, 0, 0)  # red on the upper half of the box
    rgb[30:40, 10:50] = (0, 0, 255)
    return rgb


def recognizer_for_colour(image):
    top = image.getpixel((image.width // 2, 2))
    return "UPRIGHT" if top[0] > top[2] else "FLIPPED"


def test_pipeline_reads_box_upright_whatever_the_corner_order():
    shuffled = TOP_LEFT_FIRST[2:] + TOP_LEFT_FIRST[:2]
    pipeline = OcrPipeline(lambda _: [(shuffled, 0.9)], recognizer_for_colour)
    regions = pipeline.run(striped_image())
    assert regions[0]["text"] == "UPRIGHT"
    assert regions[0]["score"] == pytest.approx(0.9)
    assert regions[0]["points"][0] == [10.0, 20.0]


def test_pipeline_applies_score_threshold():
    pipeline = OcrPipeline(lambda _: [(TOP_LEFT_FIRST, 0.3)], lambda _: "X", min_score=0.5)
    assert pipeline.run(striped_image()) == []


def test_pipeline_skips_tiny_boxes():
    tiny = [[10, 20], [11, 20], [11, 21], [10, 21]]
    called = []
    pipeline = OcrPipeline(lambda _: [(tiny, 0.9)], lambda image: called.append(image) or "X")
    assert pipeline.run(striped_image()) == []
    assert called == []


def test_recognizer_receives_pil_image():
    seen = []

    def recognize(image):
        seen.append(image)
        return "X"

    OcrPipeline(lambda _: [(TOP_LEFT_FIRST, 0.9)], recognize).run(striped_image())
    assert isinstance(seen[0], Image.Image)
    assert seen[0].size == (40, 20)
