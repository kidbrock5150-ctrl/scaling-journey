"""Checks for a trained model artifact.

These tests activate only when ``models/coin_model.tflite`` exists. The repo does
not ship one yet (see README: the synthetic runs did not reach a deployable bar),
so the API runs the heuristic engine and these tests skip rather than pretend a
model is present.
"""

import json
from pathlib import Path

import pytest

import catalog

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "coin_model.tflite"
LABELS_PATH = ROOT / "models" / "labels.json"
CARD_PATH = ROOT / "models" / "model_card.json"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="no trained model in models/ - API runs the heuristic engine",
)


def _runtime_available() -> bool:
    for module in ("tflite_runtime.interpreter", "ai_edge_litert.interpreter"):
        try:
            __import__(module)
            return True
        except ImportError:
            continue
    try:
        __import__("tensorflow")
        return True
    except ImportError:
        return False


def test_labels_match_catalogue():
    assert MODEL_PATH.stat().st_size > 0
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    assert labels
    assert all(label in catalog.VALUE_TABLE for label in labels), labels
    if CARD_PATH.exists():
        card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
        assert card["classes"] == labels
        assert 0.0 < card["tflite_test_accuracy"] <= 1.0


def test_engine_loads_model_and_labels():
    if not _runtime_available():
        pytest.skip("no TFLite runtime installed")

    import engine

    loaded = engine.ModelEngine(str(MODEL_PATH), str(LABELS_PATH))
    loaded.load()
    assert loaded.available, loaded.error
    assert loaded.labels == json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def test_model_beats_chance_on_unseen_renders():
    if not _runtime_available():
        pytest.skip("no TFLite runtime installed")

    import engine
    from training.synth import CLASSES, render

    loaded = engine.ModelEngine(str(MODEL_PATH), str(LABELS_PATH))
    loaded.load()
    assert loaded.available, loaded.error

    # Seeds far outside the training/validation/test ranges.
    correct = 0
    total = 0
    for class_index, name in enumerate(CLASSES):
        for seed in range(90_000, 90_006):
            predictions = loaded.predict(render(seed + class_index * 31, name))
            assert predictions, f"no predictions for {name}"
            if predictions[0]["error_type"] == name:
                correct += 1
            total += 1
    accuracy = correct / total
    # Smoke bar, not the model's headline score: proves the artifact loads and
    # predicts far better than chance (0.2 for five classes).
    assert accuracy >= 0.6, f"model accuracy on unseen renders too low: {accuracy:.2f}"
