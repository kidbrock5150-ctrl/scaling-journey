"""Computer-vision analysis for CashCatch.

Pipeline for ``POST /analyze``:

1. ``decode_image`` turns uploaded bytes into a normalized RGB image.
2. A quality gate measures resolution, focus, exposure, glare and framing so a
   bad photo is reported as ``Inconclusive`` instead of a confident guess.
3. Screening (and classification, when a model is installed):
   * ``model``    - a TensorFlow Lite classifier loaded by :mod:`engine`.
   * ``heuristic``- used when no model is installed. It measures the photo and
     the coin's surface (focus-gated edge periodicity, strong local edges) and
     always reports "No Error Detected". Its cue was measured against rendered
     coins and did not separate the classes, so it does not name a variety -
     naming one on a coin flip would attach a misleading dollar figure. Raw
     measurements are returned in ``signals``.

The heuristic weights are hand-tuned, *not* trained or validated against
labelled coins. Treat its output as a prompt to look closer with a loupe, never
as a grade, attribution or appraisal.
"""

from __future__ import annotations

import io
import logging
import math
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import catalog

LOG = logging.getLogger("cashcatch.analyzer")

ANALYSIS_EDGE = 900  # working resolution for feature extraction
# Doubled-die offset as a fraction of coin radius. Fixing the search band in
# pixels instead would make the measure depend on how the upload was resized.
DOUBLING_LAGS = (0.03, 0.13)
QUALITY_EDGE = 512  # working resolution for focus/exposure metrics
MIN_LONG_EDGE = 320  # below this the crop is too small to screen

CONFIDENCE_KIND_MODEL = "model_probability"
CONFIDENCE_KIND_HEURISTIC = "heuristic_screen"


class UnreadableImage(ValueError):
    """Raised when the uploaded bytes are not a decodable image."""


# --------------------------------------------------------------------- decode
def decode_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into an RGB image, honouring EXIF orientation."""
    if not data:
        raise UnreadableImage("Empty image payload.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnreadableImage(
            "File is not a readable image. Use JPEG, PNG, WebP or BMP."
        ) from exc

    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


# ----------------------------------------------------------------- primitives
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _resize(image: Image.Image, edge: int) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= edge:
        return image
    scale = edge / float(longest)
    return image.resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        Image.BILINEAR,
    )


def _sharpness_score(sharpness_raw: float) -> float:
    """Map Laplacian variance to 0..1 (about 12 -> 0, 100 -> 1)."""
    return _clamp((math.log10(sharpness_raw + 1.0) - 1.1) / 0.9)


def _laplacian(gray: np.ndarray) -> np.ndarray:
    """3x3 Laplacian over the interior of a grayscale image."""
    if min(gray.shape) < 3:
        return np.zeros((0, 0), dtype=np.float32)
    center = 4.0 * gray[1:-1, 1:-1]
    up = gray[:-2, 1:-1]
    down = gray[2:, 1:-1]
    left = gray[1:-1, :-2]
    right = gray[1:-1, 2:]
    return center - up - down - left - right


def _gradient(gray: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude."""
    grad_x = np.zeros_like(gray)
    grad_y = np.zeros_like(gray)
    if gray.shape[1] >= 3:
        grad_x[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) / 2.0
    if gray.shape[0] >= 3:
        grad_y[1:-1, :] = (gray[2:, :] - gray[:-2, :]) / 2.0
    return np.hypot(grad_x, grad_y)


def _erode_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Shrink a boolean mask so rim edges do not dominate interior statistics."""
    for _ in range(iterations):
        if not mask.any():
            return mask
        shrunk = mask.copy()
        shrunk[1:, :] &= mask[:-1, :]
        shrunk[:-1, :] &= mask[1:, :]
        shrunk[:, 1:] &= mask[:, :-1]
        shrunk[:, :-1] &= mask[:, 1:]
        shrunk[0, :] = False
        shrunk[-1, :] = False
        shrunk[:, 0] = False
        shrunk[:, -1] = False
        mask = shrunk
    return mask


def _foreground(gray: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Coarse coin mask from the frame's border colour.

    Returns ``(mask, coverage, center_offset)`` where offset is 0 when the
    subject is perfectly centered and 1 at a corner of the frame.
    """
    height, width = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    background = float(np.median(border))
    mask = np.abs(gray - background) > 30.0
    coverage = float(mask.mean())
    if not mask.any():
        return mask, 0.0, 0.0
    rows, cols = np.nonzero(mask)
    center_x = float(cols.mean()) / max(width - 1, 1)
    center_y = float(rows.mean()) / max(height - 1, 1)
    offset = _clamp(math.hypot(center_x - 0.5, center_y - 0.5) / 0.7071)
    return mask, coverage, offset


# -------------------------------------------------------------------- quality
def _quality_report(image: Image.Image) -> dict:
    width, height = image.size
    longest = max(width, height)
    if min(width, height) < 16:
        return {
            "ok": False,
            "score": 0.0,
            "flags": ["image_too_small"],
            "metrics": {"width": width, "height": height},
            "advice": ["Retake the photo with the coin filling most of the frame."],
        }

    work = _resize(image, QUALITY_EDGE)
    gray = np.asarray(work.convert("L"), dtype=np.float32)

    sharpness_raw = float(_laplacian(gray).var()) if gray.size else 0.0
    sharpness = _sharpness_score(sharpness_raw)
    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 255.0)
    glare = float((gray >= 250).mean())
    _, coverage, offset = _foreground(gray)

    exposure = _clamp(1.0 - abs(brightness - 0.5) / 0.45) * (0.5 if contrast < 0.05 else 1.0)
    framing = _clamp(min(coverage / 0.25, 1.0)) * (1.0 - 0.5 * offset)

    flags = []
    advice = []
    if longest < MIN_LONG_EDGE:
        flags.append("image_too_small")
        advice.append("Use a higher-resolution photo (at least 320 px on the long edge).")
    if sharpness < 0.3:
        flags.append("image_blurry")
        advice.append("Hold steady or tap to focus; fine doubling needs a sharp macro photo.")
    if brightness < 0.2:
        flags.append("underexposed")
        advice.append("Add light - the coin is too dark to screen reliably.")
    if brightness > 0.9:
        flags.append("overexposed")
        advice.append("Reduce the light so the relief is not blown out.")
    if glare > 0.05:
        flags.append("glare")
        advice.append("Move the light off-axis to remove the hot spot.")
    if coverage < 0.05:
        flags.append("coin_too_small")
        advice.append("Fill the frame with the coin.")
    elif offset > 0.25:
        flags.append("coin_not_centered")
        advice.append("Center the coin in the frame for consistent framing.")

    score = 0.55 * sharpness + 0.25 * exposure + 0.20 * framing
    ok = (
        score >= 0.45
        and sharpness >= 0.25
        and "image_too_small" not in flags
        and "coin_too_small" not in flags
    )
    if not ok and not advice:
        advice.append("Retake the photo in bright, even light with the coin filling the frame.")

    return {
        "ok": ok,
        "score": round(score, 3),
        "flags": flags,
        "metrics": {
            "width": width,
            "height": height,
            "sharpness": round(sharpness_raw, 2),
            "brightness": round(brightness, 3),
            "contrast": round(contrast, 3),
            "glare_fraction": round(glare, 4),
            "coverage": round(coverage, 3),
            "center_offset": round(offset, 3),
        },
        "advice": advice,
    }


# ------------------------------------------------------------------- features
def _coin_radius(mask: np.ndarray, shape: tuple) -> float:
    """Coin radius in pixels from the foreground mask extent."""
    if not mask.any():
        return min(shape) / 2.0
    rows, cols = np.nonzero(mask)
    span = ((rows.max() - rows.min()) + (cols.max() - cols.min())) / 2.0
    return max(span / 2.0, 1.0)


def _periodicity(gray: np.ndarray, low_lag: int, high_lag: int) -> float:
    """Strength of repeating edge detail at a given pixel offset.

    Doubled dies produce parallel secondary edges; in the gradient map that
    shows up as a ridge in the small-lag autocorrelation. Ordinary random
    texture decays immediately, so a high value is a weak hint, not proof.

    The lag band is supplied by the caller as a fraction of the coin radius, so
    the same doubling is measured whether the upload is 500 px or 4000 px wide,
    and resampling ringing (a fixed number of pixels regardless of coin size)
    stays out of the band.
    """
    grad = _gradient(gray)
    grad = grad - float(grad.mean())
    deviation = float(grad.std())
    if deviation < 1e-6:
        return 0.0

    spectrum = np.fft.rfft2(grad)
    autocorr = np.fft.irfft2(spectrum * np.conj(spectrum), s=grad.shape)
    autocorr = np.fft.fftshift(autocorr)
    peak = float(autocorr.max())
    if peak <= 0:
        return 0.0
    autocorr = autocorr / peak

    center_y, center_x = autocorr.shape[0] // 2, autocorr.shape[1] // 2
    lags = range(max(2, low_lag), max(max(2, low_lag) + 1, high_lag + 1))
    samples = []
    for lag in lags:
        if center_x + lag < autocorr.shape[1]:
            samples.append(float(autocorr[center_y, center_x + lag]))
        if center_y + lag < autocorr.shape[0]:
            samples.append(float(autocorr[center_y + lag, center_x]))
        if center_y + lag < autocorr.shape[0] and center_x + lag < autocorr.shape[1]:
            samples.append(0.75 * float(autocorr[center_y + lag, center_x + lag]))
    if not samples:
        return 0.0
    return _clamp(max(samples))


def _signals(image: Image.Image, quality: dict) -> dict:
    work = _resize(image, ANALYSIS_EDGE)
    gray = np.asarray(work.convert("L"), dtype=np.float32)
    grad = _gradient(gray)

    mask, coverage, _ = _foreground(gray)
    interior = _erode_mask(mask, 20) if coverage > 0.02 else mask
    if int(interior.sum()) < 64:
        interior = mask
    if int(interior.sum()) >= 64:
        edges = grad[interior]
    else:
        edges = grad.ravel()

    # Thin local features (cracks, cuds, PMD) vanish in an average gradient, so
    # count the share of the coin whose edges stand well above its own median.
    if edges.size:
        ceiling = max(6.0, 3.0 * float(np.median(edges)))
        strong_fraction = float((edges > ceiling).mean())
    else:
        strong_fraction = 0.0

    focus = _sharpness_score(float(quality["metrics"].get("sharpness", 0.0)))
    radius = _coin_radius(mask, gray.shape)
    low_lag = max(2, int(round(DOUBLING_LAGS[0] * radius)))
    high_lag = max(low_lag + 4, int(round(DOUBLING_LAGS[1] * radius)))
    # Soft photos also fake small-offset periodicity, so gate the result on focus.
    repeated_edge = _clamp(_periodicity(gray, low_lag, high_lag) * (0.35 + 0.65 * focus))

    return {
        "repeated_edge": round(repeated_edge, 3),
        "surface_texture": round(_clamp(strong_fraction / 0.015), 3),
        "strong_edge_fraction": round(strong_fraction, 4),
        "focus": round(focus, 3),
    }


def _heuristic_candidates(signals: dict, quality_score: float) -> list:
    """Return the only verdict this screener can support.

    The screener has no classifier, and its one candidate cue - small-offset
    edge periodicity - does not separate doubled dies from normal coins. Over 60
    rendered coins, normal coins scored *higher* than doubled ones (median 0.39
    vs 0.20; 7/40 normal coins and 3/20 doubled ones passed 0.55). Any threshold
    on that cue therefore produces more false variety claims than true ones, and
    a false claim here comes with a dollar figure attached. So the screener
    reports what it can support - nothing found - and ``signals`` still carries
    the raw measurements for anyone who wants to look closer.
    """
    quality = _clamp(quality_score)
    surface = float(signals.get("surface_texture", 0.0))
    confidence = _clamp(0.45 + 0.4 * quality - 0.25 * surface)
    return [{"error_type": "No Error Detected", "confidence": round(confidence, 3)}]
    return [
        {"error_type": name, "confidence": round(value, 3)}
        for name, value in sorted(scored.items(), key=lambda item: item[1], reverse=True)
    ]


# --------------------------------------------------------------------- public
def analyze(
    image: Image.Image,
    denomination: Optional[str] = None,
    model=None,
) -> dict:
    """Screen a coin photo and return the JSON body served by ``/analyze``."""
    denomination_key = catalog.normalize_denomination(denomination)
    quality = _quality_report(image)
    using_model = bool(model is not None and getattr(model, "available", False))
    engine_name = "model" if using_model else "heuristic"

    if not quality["ok"]:
        result = {
            "error_type": "Inconclusive",
            "confidence": 0.0,
            "confidence_kind": CONFIDENCE_KIND_MODEL if using_model else CONFIDENCE_KIND_HEURISTIC,
            "severity": "unknown",
            "denomination": denomination_key,
            "estimated_value": None,
            "notes": ["Photo quality is too low to screen this coin."],
            "signals": {},
        }
        return {
            "status": "ok",
            "engine": engine_name,
            "result": result,
            "candidates": [],
            "quality": quality,
            "disclaimer": catalog.DISCLAIMER,
        }

    signals = {}
    if using_model:
        predictions = model.predict(image)
        if not predictions:
            using_model = False
            engine_name = "heuristic"
    if not using_model:
        signals = _signals(image, quality)
        predictions = _heuristic_candidates(signals, quality["score"])

    top = predictions[0]
    error_type = top["error_type"]
    confidence = float(top["confidence"])
    severity = catalog.severity_for(confidence, error_type)
    estimated_value = catalog.estimate(error_type, denomination_key, severity)

    if using_model:
        notes = [
            "Classification comes from the installed TFLite model.",
            "Confirm the variety against a reference guide before valuing the coin.",
        ]
    else:
        notes = [
            "No trained model is installed: this checks photo quality and surface "
            "activity only, so it cannot confirm or rule out a variety.",
            "Signals are uncalibrated; confirm anything you see with a loupe and a reference guide.",
        ]
        if error_type == "No Error Detected":
            notes.append(
                "No error pattern detected - this is not a clean bill of health, just "
                "nothing found by this screen."
            )
        if signals.get("surface_texture", 0.0) >= 0.6:
            notes.append(
                "Heavy local edge activity on the surface: scratches or damage can "
                "hide a variety, so inspect the coin by hand."
            )

    return {
        "status": "ok",
        "engine": engine_name,
        "result": {
            "error_type": error_type,
            "confidence": round(confidence, 3),
            "confidence_kind": (
                CONFIDENCE_KIND_MODEL if using_model else CONFIDENCE_KIND_HEURISTIC
            ),
            "severity": severity,
            "denomination": denomination_key,
            "estimated_value": estimated_value,
            "notes": notes,
            "signals": signals,
        },
        "candidates": predictions[:4],
        "quality": quality,
        "disclaimer": catalog.DISCLAIMER,
    }
