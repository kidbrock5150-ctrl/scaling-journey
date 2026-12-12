"""Optional TensorFlow Lite classifier for CashCatch.

A trained model is picked up at import time (never fatal):

* ``MODEL_PATH``   default ``models/coin_model.tflite``
* ``MODEL_LABELS`` default ``labels.json`` next to the model

``labels.json`` is a JSON array of class names in output order, or an object
``{"labels": [...]}``. When the file is missing, classes are named
``class_<index>``.

When no model is installed the service runs on :mod:`analyzer`'s heuristic
screener and this engine reports ``available == False``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

LOG = logging.getLogger("cashcatch.engine")

# Absolute so the default works regardless of the process working directory.
DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent / "models" / "coin_model.tflite")


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else exp


def _interpreter_class():
    """Import a TFLite interpreter without pulling in all of TensorFlow if possible."""
    try:  # tiny runtime, preferred on memory-constrained hosts like Render free
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        pass
    try:  # LiteRT ships standalone wheels for Python 3.12+
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf  # imported lazily; it is a heavy dependency

        return tf.lite.Interpreter
    except ImportError as exc:  # pragma: no cover - depends on the host image
        raise RuntimeError(
            "No TFLite runtime installed. Install requirements-ml.txt "
            "(ai-edge-litert) or run without a model."
        ) from exc


class ModelEngine:
    def __init__(self, model_path: Optional[str], labels_path: Optional[str] = None):
        self.model_path = Path(model_path) if model_path else None
        if labels_path:
            self.labels_path = Path(labels_path)
        elif self.model_path:
            self.labels_path = self.model_path.with_name("labels.json")
        else:
            self.labels_path = None
        self._interpreter = None
        self._input_index: Optional[int] = None
        self._input_dtype = None
        self._input_shape: Tuple[int, int] = (0, 0)
        self._input_scale = 0.0
        self._input_zero = 0
        self.labels: List[str] = []
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_env(cls) -> "ModelEngine":
        path = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
        labels = os.environ.get("MODEL_LABELS")
        model = cls(path, labels)
        model.load()
        return model

    @property
    def available(self) -> bool:
        return self._interpreter is not None

    def load(self) -> None:
        if not self.model_path or not self.model_path.exists():
            LOG.info("No TFLite model at %s; using heuristic screener.", self.model_path)
            return
        try:
            interpreter = _interpreter_class()(model_path=str(self.model_path))
            interpreter.allocate_tensors()
            detail = interpreter.get_input_details()[0]
            shape = detail["shape"]
            if len(shape) != 4:
                raise ValueError(f"expected a 4-D input, got shape {shape}")
            self._interpreter = interpreter
            self._input_index = detail["index"]
            self._input_dtype = detail["dtype"]
            self._input_shape = (int(shape[1]), int(shape[2]))
            scale, zero = detail.get("quantization", (0.0, 0))
            self._input_scale = float(scale or 0.0)
            self._input_zero = int(zero or 0)
            self.labels = self._read_labels(interpreter)
            LOG.info(
                "Loaded TFLite model %s (input %sx%s, %d labels)",
                self.model_path,
                self._input_shape[0],
                self._input_shape[1],
                len(self.labels),
            )
        except Exception as exc:  # a bad model must not take the API down
            self.error = str(exc)
            LOG.warning("Could not load TFLite model %s: %s", self.model_path, exc)

    def _read_labels(self, interpreter) -> List[str]:
        output_shape = interpreter.get_output_details()[0]["shape"]
        classes = int(np.prod(output_shape[1:])) if len(output_shape) > 1 else 1
        if self.labels_path and self.labels_path.exists():
            raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
            labels = raw.get("labels") if isinstance(raw, dict) else raw
            if isinstance(labels, list) and labels:
                if len(labels) != classes:
                    LOG.warning(
                        "labels.json has %d entries but the model outputs %d classes",
                        len(labels),
                        classes,
                    )
                return [str(item) for item in labels][:classes]
        return [f"class_{index}" for index in range(classes)]

    # -------------------------------------------------------------- inference
    def predict(self, image: Image.Image, limit: int = 4) -> List[dict]:
        """Return ``[{"error_type": str, "confidence": float}, ...]``, best first."""
        if not self.available:
            return []
        height, width = self._input_shape
        rgb = image.convert("RGB").resize((width, height), Image.BILINEAR)
        batch = np.asarray(rgb, dtype=np.float32)

        if np.issubdtype(self._input_dtype, np.floating):
            batch = batch / 255.0
            if self._input_scale > 0:
                batch = batch / self._input_scale + self._input_zero
        batch = batch.astype(self._input_dtype)

        self._interpreter.set_tensor(self._input_index, np.expand_dims(batch, axis=0))
        self._interpreter.invoke()
        output_detail = self._interpreter.get_output_details()[0]
        scores = np.asarray(
            self._interpreter.get_tensor(output_detail["index"])[0], dtype=np.float32
        ).ravel()

        scale, zero = output_detail.get("quantization", (0.0, 0))
        if scale:
            scores = (scores - int(zero or 0)) * float(scale)
        if scores.size and (scores.min() < 0.0 or abs(float(scores.sum()) - 1.0) > 0.01):
            scores = _softmax(scores)

        order = np.argsort(scores)[::-1][:limit]
        return [
            {
                "error_type": self.labels[index] if index < len(self.labels) else f"class_{index}",
                "confidence": round(float(scores[index]), 4),
            }
            for index in order
        ]
