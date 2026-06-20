import pytest
from fastapi.testclient import TestClient
from service.app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["architecture"] == "RT-DETR"
    assert data["model_loaded"] is True


def test_predict_no_file():
    response = client.post("/predict")
    assert response.status_code == 422


def test_stats():
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_predictions" in data
    assert "average_latency_ms" in data


def test_history():
    response = client.get("/history")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_predict_with_image(tmp_path):
    # Создаем тестовое изображение
    from PIL import Image
    import io

    img = Image.new("RGB", (640, 480), color="white")
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "detections_count" in data
    assert "annotated_image_base64" in data