"""Train, evaluate and export the CashCatch TFLite classifier.

    python -m training.train_model                     # defaults
    python -m training.train_model --per-class 900 --epochs 20

Writes ``models/coin_model.tflite``, ``models/labels.json`` and
``models/model_card.json``. Training data comes from :mod:`training.synth`; see
the model card for accuracy on the synthetic test split and the (important)
limitation that it has not been validated on real coin photographs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image

from training.synth import CLASSES, render

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_split(per_class: int, size: int, seed_base: int):
    """Render ``per_class`` images per class starting at ``seed_base``."""
    total = per_class * len(CLASSES)
    images = np.empty((total, size, size, 3), dtype=np.uint8)
    labels = np.empty((total,), dtype=np.int32)
    index = 0
    for class_index, name in enumerate(CLASSES):
        for offset in range(per_class):
            image = render(seed_base + index, name).resize((size, size), Image.BILINEAR)
            images[index] = np.asarray(image, dtype=np.uint8)
            labels[index] = class_index
            index += 1
    return images, labels


def build_model(image_size: int, class_count: int):
    import tensorflow as tf

    # NO_AUGMENT: the renderer already applies blur, rotation, noise, JPEG and
    # lighting augmentation, so in-model augmentation only adds a train/val
    # distribution gap (it caused confident-but-wrong validation loss).
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = inputs
    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(96, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(48, activation="relu")(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="scores")(x)

    return tf.keras.Model(inputs, outputs, name="cashcatch_classifier")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=700)
    parser.add_argument("--val-per-class", type=int, default=80)
    parser.add_argument("--test-per-class", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1776)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args()

    import tensorflow as tf

    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    size = args.image_size

    train_count = args.per_class * len(CLASSES)
    val_base = train_count
    test_base = val_base + args.val_per_class * len(CLASSES)

    print(f"Rendering train split ({train_count} images)...", flush=True)
    train_x, train_y = build_split(args.per_class, size, 0)
    print(f"Rendering validation split ({args.val_per_class * len(CLASSES)} images)...", flush=True)
    val_x, val_y = build_split(args.val_per_class, size, val_base)
    print(f"Rendering test split ({args.test_per_class * len(CLASSES)} images)...", flush=True)
    test_x, test_y = build_split(args.test_per_class, size, test_base)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(train_count)
    train_x, train_y = train_x[order], train_y[order]

    def dataset(images, labels, shuffle: bool):
        ds = tf.data.Dataset.from_tensor_slices((images, labels))
        if shuffle:
            ds = ds.shuffle(len(images), seed=args.seed, reshuffle_each_iteration=True)
        return ds.map(
            lambda image, label: (tf.cast(image, tf.float32) / 255.0, label),
            num_parallel_calls=tf.data.AUTOTUNE,
        ).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = dataset(train_x, train_y, True)
    val_ds = dataset(val_x, val_y, False)

    steps_per_epoch = max(1, int(np.ceil(train_count / args.batch_size)))
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.learning_rate,
        decay_steps=steps_per_epoch * args.epochs,
        alpha=0.05,
    )
    model = build_model(size, len(CLASSES))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(schedule),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary(print_fn=lambda line: print(f"  {line}"))

    checkpoint_path = args.out / "best.weights.h5"
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                save_best_only=True,
                save_weights_only=True,
                verbose=0,
            ),
        ],
    )
    model.load_weights(str(checkpoint_path))
    checkpoint_path.unlink(missing_ok=True)

    test_probabilities = model.predict(test_x.astype(np.float32) / 255.0, batch_size=64, verbose=0)
    keras_predictions = test_probabilities.argmax(axis=1)
    keras_accuracy = float((keras_predictions == test_y).mean())

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    model_path = args.out / "coin_model.tflite"
    model_path.write_bytes(tflite_bytes)

    labels_path = args.out / "labels.json"
    labels_path.write_text(json.dumps(list(CLASSES), indent=2) + "\n", encoding="utf-8")

    # Verify the exported artifact itself, not just the Keras model.
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    tflite_predictions = []
    for index in range(len(test_x)):
        batch = test_x[index : index + 1].astype(np.float32) / 255.0
        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        tflite_predictions.append(int(np.argmax(interpreter.get_tensor(output_detail["index"])[0])))
    tflite_predictions = np.asarray(tflite_predictions)
    tflite_accuracy = float((tflite_predictions == test_y).mean())

    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for truth, prediction in zip(test_y, tflite_predictions):
        confusion[truth, prediction] += 1
    per_class_recall = {
        name: round(float(confusion[index, index] / max(confusion[index].sum(), 1)), 4)
        for index, name in enumerate(CLASSES)
    }

    card = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tensorflow": tf.__version__,
        "classes": list(CLASSES),
        "image_size": size,
        "train_images": int(train_count),
        "validation_images": int(len(val_x)),
        "test_images": int(len(test_x)),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "keras_test_accuracy": round(keras_accuracy, 4),
        "tflite_test_accuracy": round(tflite_accuracy, 4),
        "per_class_recall": per_class_recall,
        "confusion_matrix": confusion.tolist(),
        "final_train_accuracy": round(float(history.history["accuracy"][-1]), 4),
        "final_val_accuracy": round(float(history.history["val_accuracy"][-1]), 4),
        "model_bytes": len(tflite_bytes),
        "dataset": (
            "Synthetic renders from training/synth.py: coin-like planchets with rim, "
            "device, legend and mint mark, plus per-class mutations and photographic "
            "augmentation (lighting ramp, noise, blur, rotation, JPEG)."
        ),
        "limitations": (
            "Trained only on synthetic renders. Accuracy figures are for the synthetic "
            "test split with disjoint seeds; performance on real coin photographs is "
            "unmeasured and must be validated on a labelled set before the API's model "
            "output is treated as identification."
        ),
        "training_seconds": round(time.time() - started, 1),
    }
    (args.out / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    print("\n=== CashCatch model ===")
    if tflite_accuracy < 0.5:
        print(
            "WARNING: test accuracy barely beats chance (0.2) - the run did not "
            "converge. Do not ship these artifacts.",
            flush=True,
        )
    print(f"classes           : {', '.join(CLASSES)}")
    print(f"test accuracy     : keras={keras_accuracy:.4f} tflite={tflite_accuracy:.4f}")
    print(f"per-class recall  : {per_class_recall}")
    print(f"confusion matrix  :\n{confusion}")
    print(f"model size        : {len(tflite_bytes) / 1024:.1f} KiB -> {model_path}")
    print(f"elapsed           : {card['training_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
