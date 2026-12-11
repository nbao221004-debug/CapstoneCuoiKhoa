import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from service.app import create_app
from service.ocr_service import OcrService

BOX = [[10, 20], [50, 20], [50, 40], [10, 40]]


def jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (100, 80), (200, 30, 30)).save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture
def client():
    app = create_app(lambda: OcrService(lambda rgb: [(BOX, 0.9)], lambda image: "CHỮ"))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_demo_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "v1/ocr" in response.text


def test_ocr(client):
    response = client.post("/v1/ocr", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["text"] == "CHỮ"


def test_bad_image_returns_clear_error(client):
    response = client.post("/v1/ocr", files={"file": ("a.jpg", b"xx", "image/jpeg")})
    assert response.status_code == 400
    assert response.json()["error"]


def test_bad_threshold(client):
    files = {"file": ("a.jpg", jpeg(), "image/jpeg")}
    assert client.post("/v1/ocr", files=files, data={"conf_threshold": "2"}).status_code == 422


def test_internal_error_returns_500_without_details():
    def broken(rgb):
        raise RuntimeError("secret path C:/weights")

    app = create_app(lambda: OcrService(broken, lambda image: ""))
    with TestClient(app) as test_client:
        response = test_client.post("/v1/ocr", files={"file": ("a.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 500
    assert "secret" not in response.text
