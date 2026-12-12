import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

import app as app_module
import catalog


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


def _coin_photo(size=(900, 900), noisy=True, seed=0) -> bytes:
    """Synthetic coin: bright disc on a dark background, optional sensor noise."""
    image = Image.new("RGB", size, (24, 24, 28))
    draw = ImageDraw.Draw(image)
    margin = int(size[0] * 0.12)
    draw.ellipse(
        [margin, margin, size[0] - margin, size[1] - margin],
        fill=(168, 150, 112),
        outline=(90, 80, 60),
        width=6,
    )
    if noisy:
        rng = np.random.default_rng(seed)
        pixels = np.asarray(image, dtype=np.int16)
        pixels = np.clip(pixels + rng.integers(-18, 18, pixels.shape), 0, 255)
        image = Image.fromarray(pixels.astype(np.uint8), "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _rendered_coin_photo(seed, error_type="No Error Detected", size=900) -> bytes:
    """A rendered coin cropped to fill the frame, as a phone photo would."""
    from training.synth import render

    image = render(seed, error_type)
    gray = np.asarray(image.convert("L"))
    rows, cols = np.nonzero(gray > 55)
    pad = 8
    image = image.crop(
        (cols.min() - pad, rows.min() - pad, cols.max() + pad, rows.max() + pad)
    )
    image = image.resize((size, size), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _upload(client, data, *, denomination=None, filename="coin.png", content_type="image/png"):
    payload = {"image": (io.BytesIO(data), filename)}
    if denomination:
        payload["denomination"] = denomination
    return client.post("/analyze", data=payload, content_type="multipart/form-data")


def test_index_reports_engine(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["engine"] in {"model", "heuristic"}


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_missing_image_is_rejected(client):
    response = client.post("/analyze", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "No image" in response.get_json()["error"]


def test_non_image_is_rejected(client):
    response = _upload(client, b"not an image at all", filename="notes.txt")
    assert response.status_code == 415
    assert response.get_json()["error"]


def test_valid_photo_returns_screening_result(client):
    response = _upload(client, _coin_photo(), denomination="quarter")
    assert response.status_code == 200
    body = response.get_json()

    assert body["status"] == "ok"
    assert body["engine"] in {"model", "heuristic"}
    result = body["result"]
    assert result["denomination"] == "quarter"
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["error_type"] in set(catalog.VALUE_TABLE) | {"Inconclusive"}
    assert result["estimated_value"]["formatted"].startswith("$")
    assert result["estimated_value"]["min_usd"] <= result["estimated_value"]["max_usd"]
    assert body["candidates"]
    assert body["disclaimer"]


def test_denomination_alias_is_normalized(client):
    response = _upload(client, _coin_photo(), denomination="1c")
    assert response.status_code == 200
    assert response.get_json()["result"]["denomination"] == "penny"


def test_unknown_denomination_falls_back(client):
    response = _upload(client, _coin_photo())
    assert response.status_code == 200
    assert response.get_json()["result"]["denomination"] == "unknown"


def test_tiny_photo_is_inconclusive(client):
    response = _upload(client, _coin_photo(size=(40, 40), noisy=False))
    assert response.status_code == 200
    body = response.get_json()
    assert body["result"]["error_type"] == "Inconclusive"
    assert body["result"]["estimated_value"] is None
    assert "image_too_small" in body["quality"]["flags"]
    assert body["quality"]["advice"]
    assert body["result"]["signals"] == {}


def test_base64_json_input(client):
    import base64

    encoded = base64.b64encode(_coin_photo(size=(640, 640))).decode("ascii")
    response = client.post(
        "/analyze",
        json={"image_base64": f"data:image/png;base64,{encoded}", "denomination": "nickel"},
    )
    assert response.status_code == 200
    assert response.get_json()["result"]["denomination"] == "nickel"


def test_invalid_base64_is_rejected(client):
    response = client.post("/analyze", json={"image_base64": "!!!not-base64!!!"})
    assert response.status_code == 400
    assert "base64" in response.get_json()["error"]


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 2048)
    response = _upload(client, b"x" * 8192)
    assert response.status_code == 413
    assert "limit" in response.get_json()["error"]


def test_cors_header_present(client):
    response = client.get("/healthz", headers={"Origin": "https://glide.example"})
    assert response.headers["Access-Control-Allow-Origin"] == "*"
    assert "POST" in response.headers["Access-Control-Allow-Methods"]


def test_unknown_endpoint_returns_json(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.get_json()["error"]


def test_browser_gets_uploader_page(client):
    response = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert b"/analyze" in response.data


def test_demo_page_is_served(client):
    response = client.get("/demo")
    assert response.status_code == 200
    assert response.mimetype == "text/html"


def test_normal_coin_is_not_flagged_as_doubled(client):
    """Guards the screener's worst failure: naming a variety on a normal coin."""
    for seed in (91000, 91001, 91002, 91003):
        response = _upload(client, _rendered_coin_photo(seed), denomination="quarter")
        assert response.status_code == 200
        body = response.get_json()
        assert body["result"]["error_type"] != "Doubled Die", seed
