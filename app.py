"""CashCatch AI backend.

Flask service behind the CashCatch Glide app: accepts a coin photo and returns
an error screening result with a rough value range.

Run locally::

    pip install -r requirements.txt
    python app.py                      # http://127.0.0.1:5000

Production (Render)::

    gunicorn --workers 2 --timeout 60 --bind 0.0.0.0:$PORT app:app
"""

from __future__ import annotations

import base64
import binascii
import logging
import os

from flask import Flask, jsonify, request, send_file

import analyzer
import catalog
import engine

LOG = logging.getLogger("cashcatch")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "12"))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_PAGE = os.path.join(BASE_DIR, "demo.html")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(MAX_UPLOAD_MB * 1024 * 1024)
app.json.sort_keys = False

model_engine = engine.ModelEngine.from_env()


def engine_name() -> str:
    return "model" if model_engine.available else "heuristic"


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------- payload
def _read_request() -> tuple:
    """Return ``(image_bytes, denomination)`` from multipart or JSON input."""
    if request.files:
        upload = request.files.get("image") or next(iter(request.files.values()))
        if upload is None or not upload.filename:
            raise ApiError("Upload the photo under the 'image' form field.", 400)
        return upload.read(), request.form.get("denomination")

    data = request.get_json(silent=True) or {}
    encoded = data.get("image_base64") or data.get("image")
    if not encoded:
        raise ApiError(
            "No image supplied. Send multipart form-data with an 'image' file, "
            "or JSON with 'image_base64'.",
            400,
        )
    if isinstance(encoded, str) and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError("'image_base64' is not valid base64.", 400) from None
    if not payload:
        raise ApiError("'image_base64' decoded to an empty payload.", 400)
    return payload, data.get("denomination")


# ---------------------------------------------------------------------- routes
def _wants_html() -> bool:
    """True for a browser, False for the Glide app and other API clients."""
    accepts = request.accept_mimetypes
    return accepts["text/html"] > accepts["application/json"]


@app.get("/")
def index():
    """The uploader page in a browser, service info for an API client."""
    if _wants_html():
        return send_file(DEMO_PAGE, mimetype="text/html")
    return jsonify(
        {
            "service": "CashCatch AI backend",
            "status": "ok",
            "engine": engine_name(),
            "endpoints": {
                "analyze": "POST /analyze",
                "health": "GET /healthz",
                "uploader": "GET /demo",
            },
            "disclaimer": catalog.DISCLAIMER,
        }
    )


@app.get("/demo")
def demo():
    return send_file(DEMO_PAGE, mimetype="text/html")


@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok", "engine": engine_name()})


@app.post("/analyze")
def analyze_coin():
    payload, denomination = _read_request()
    try:
        image = analyzer.decode_image(payload)
    except analyzer.UnreadableImage as exc:
        raise ApiError(str(exc), 415) from None

    result = analyzer.analyze(image, denomination=denomination, model=model_engine)
    top = result["result"]
    LOG.info(
        "analyze engine=%s denomination=%s error_type=%s confidence=%.2f quality=%.2f",
        result["engine"],
        top["denomination"],
        top["error_type"],
        top["confidence"],
        result["quality"]["score"],
    )
    return jsonify(result)


# --------------------------------------------------------------------- errors
@app.errorhandler(ApiError)
def _handle_api_error(exc: ApiError):
    return jsonify({"error": exc.message, "status": exc.status}), exc.status


@app.errorhandler(413)
def _handle_too_large(_exc):
    return (
        jsonify(
            {
                "error": f"Image is larger than the {MAX_UPLOAD_MB:g} MB limit. "
                "Resize the photo and try again.",
                "status": 413,
            }
        ),
        413,
    )


@app.errorhandler(404)
def _handle_not_found(_exc):
    return jsonify({"error": "Unknown endpoint.", "status": 404}), 404


@app.errorhandler(405)
def _handle_bad_method(_exc):
    return jsonify({"error": "Method not allowed for this endpoint.", "status": 405}), 405


# ----------------------------------------------------------------------- CORS
@app.after_request
def _cors(response):
    origin = request.headers.get("Origin")
    if "*" in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = "*"
    elif origin and origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers.add("Vary", "Origin")
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Max-Age"] = "86400"
    return response


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
