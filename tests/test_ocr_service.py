import io
import json
import logging

import numpy as np
import pytest
from PIL import Image

from service import ocr_service as svc

BOX = [[10, 20], [50, 20], [50, 40], [10, 40]]


def jpeg(size=(100, 80), orientation=None, fmt="JPEG"):
    buffer = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[274] = orientation
    Image.new("RGB", size, (200, 30, 30)).save(buffer, fmt, exif=exif)
    return buffer.getvalue()


def fake_service(boxes=((BOX, 0.9),), text="CHỮ"):
    return svc.OcrService(lambda rgb: list(boxes), lambda image: text)


def test_load_image_applies_phone_rotation():
    rgb, scale = svc.load_image(jpeg((100, 50), orientation=6))
    assert rgb.shape[:2] == (100, 50)
    assert scale == 1


def test_large_image_is_shrunk():
    rgb, scale = svc.load_image(jpeg((4096, 1024)))
    assert max(rgb.shape[:2]) == svc.MAX_SIDE
    assert scale == pytest.approx(0.5)


@pytest.mark.parametrize(("data", "status"), [(b"", 400), (b"not an image", 400)])
def test_bad_files_are_rejected(data, status):
    with pytest.raises(svc.RequestError) as error:
        svc.load_image(data)
    assert error.value.status == status


def test_oversized_file_is_rejected():
    with pytest.raises(svc.RequestError) as error:
        svc.load_image(b"0" * (svc.MAX_BYTES + 1))
    assert error.value.status == 413


def test_unsupported_format_is_rejected():
    with pytest.raises(svc.RequestError) as error:
        svc.load_image(jpeg(fmt="GIF"))
    assert error.value.status == 415


@pytest.mark.parametrize(("value", "expected"), [(None, 0.65), ("", 0.65), ("0.3", 0.3), (0.5, 0.5)])
def test_parse_score(value, expected):
    assert svc.parse_score(value) == expected


@pytest.mark.parametrize("value", ["abc", "0", "1.5"])
def test_parse_score_rejects_bad_values(value):
    with pytest.raises(svc.RequestError) as error:
        svc.parse_score(value)
    assert error.value.status == 422


def region(x, y, text, height=20):
    return {"polygon": [[x, y], [x + 30, y], [x + 30, y + height], [x, y + height]], "text": text}


def test_join_lines_reads_top_to_bottom_then_left_to_right():
    regions = [region(100, 12, "PHÊ"), region(10, 10, "CÀ"), region(10, 60, "WIFI")]
    assert svc.join_lines(regions) == "CÀ PHÊ\nWIFI"


def test_join_lines_empty():
    assert svc.join_lines([]) == ""


def test_run_returns_designed_response():
    result = fake_service().run(jpeg())
    assert result["text"] == "CHỮ"
    assert result["regions"][0]["polygon"][0] == [10.0, 20.0]
    assert result["regions"][0]["det_conf"] == 0.9
    assert result["image_size"] == [100, 80]
    assert set(result["timing_ms"]) == {"detect", "recognize", "total"}
    assert result["model_version"]


def test_polygons_are_scaled_back_to_the_uploaded_size():
    result = fake_service().run(jpeg((4096, 1024)))
    assert result["image_size"] == [4096, 1024]
    assert result["regions"][0]["polygon"][1] == [100.0, 40.0]


def test_threshold_filters_regions():
    assert fake_service(boxes=((BOX, 0.5),)).run(jpeg())["regions"] == []
    assert len(fake_service(boxes=((BOX, 0.5),)).run(jpeg(), "0.4")["regions"]) == 1


def test_log_has_numbers_but_never_text(caplog):
    with caplog.at_level(logging.INFO, logger="ocr"):
        fake_service(text="BÍMẬT").run(jpeg())
    line = json.loads(caplog.records[-1].getMessage())
    assert line["status"] == 200 and line["regions"] == 1
    assert "BÍMẬT" not in caplog.text


def test_failure_is_logged_with_status(caplog):
    def broken(rgb):
        raise RuntimeError("model crashed")

    with caplog.at_level(logging.INFO, logger="ocr"), pytest.raises(RuntimeError):
        svc.OcrService(broken, lambda image: "").run(jpeg())
    assert json.loads(caplog.records[-1].getMessage())["status"] == 500


def test_bad_request_is_logged_with_its_status(caplog):
    with caplog.at_level(logging.INFO, logger="ocr"), pytest.raises(svc.RequestError):
        fake_service().run(b"")
    assert json.loads(caplog.records[-1].getMessage())["status"] == 400


def test_rgb_passed_to_detector():
    seen = []
    svc.OcrService(lambda rgb: seen.append(rgb) or [], lambda image: "").run(jpeg())
    assert isinstance(seen[0], np.ndarray) and seen[0].shape == (80, 100, 3)


def test_iphone_mpo_jpeg_is_accepted():
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (100, 80), (200, 30, 30)), Image.new("RGB", (50, 40))]
    frames[0].save(buffer, "MPO", save_all=True, append_images=frames[1:])
    with Image.open(io.BytesIO(buffer.getvalue())) as opened:
        assert opened.format == "MPO"
    rgb, _ = svc.load_image(buffer.getvalue())
    assert rgb.shape == (80, 100, 3)
