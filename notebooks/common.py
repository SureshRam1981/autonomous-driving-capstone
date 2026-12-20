"""Shared helpers for notebooks 01-06: paths, class list, tf.data pipeline, run log.

Kept in one small file so the two Keras approaches (02, 03) use the exact same
input pipeline and the training log is written the same way everywhere.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, IMAGES, SPLITS = ROOT / "data/raw", ROOT / "data/images", ROOT / "data/splits"
MODELS, OUTPUTS = ROOT / "models", ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
SEED = 42
IMG = 224  # input size of Approaches 1 and 2


def load_class_names():
    return json.loads((OUTPUTS / "class_names.json").read_text())


def class_weights_from(train_df):
    """Balanced class weights (Subtask 11) as {class_id: weight}."""
    from sklearn.utils.class_weight import compute_class_weight

    ids = np.arange(len(load_class_names()))
    w = compute_class_weight("balanced", classes=ids, y=train_df["class_id"].values)
    return {int(i): float(x) for i, x in zip(ids, w)}


def make_dataset(df, training, class_weights=None, batch=32, size=IMG):
    """Subtask 14: one function for train / val / test of Approaches 1 and 2.

    Yields (image, {"class": one_hot, "box": box}, {"class": weight, "box": 1}).
    Images stay in raw 0-255 pixels; scaling happens inside each model, so the
    saved models accept raw pixels and the app needs no extra preprocessing.
    Augmentation (flip + brightness/contrast) is applied to the training set only.
    """
    import tensorflow as tf

    n_classes = len(load_class_names())
    paths = [str(ROOT / p) for p in df["path"]]
    classes = df["class_id"].values.astype("int32")
    boxes = df[["xmin", "ymin", "xmax", "ymax"]].values.astype("float32")
    if class_weights:
        weights = np.array([class_weights[int(c)] for c in classes], dtype="float32")
    else:
        weights = np.ones(len(df), dtype="float32")

    def load(path, c, box, w):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.cast(tf.image.resize(img, (size, size)), tf.uint8)  # uint8 keeps the cache small
        return img, c, box, w

    def augment(img, c, box, w):
        img = tf.cast(img, tf.float32)
        flip = tf.random.uniform(()) < 0.5
        img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
        box = tf.cond(
            flip,
            lambda: tf.stack([1.0 - box[2], box[1], 1.0 - box[0], box[3]]),  # mirror the box too
            lambda: box,
        )
        img = tf.image.random_brightness(img, 25.0)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        return tf.clip_by_value(img, 0.0, 255.0), c, box, w

    def to_targets(img, c, box, w):
        img = tf.cast(img, tf.float32)
        return img, {"class": tf.one_hot(c, n_classes), "box": box}, {"class": w, "box": tf.constant(1.0)}

    ds = tf.data.Dataset.from_tensor_slices((paths, classes, boxes, weights))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df), seed=SEED).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(to_targets, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def record_training(model_name, history_df, minutes, n_params):
    """Subtask 22: one row per approach in outputs/training_summary.csv."""
    path = OUTPUTS / "training_summary.csv"
    row = {
        "model": model_name,
        "epochs_run": len(history_df),
        "best_val_loss": round(float(history_df["val_loss"].min()), 5),
        "training_minutes": round(minutes, 1),
        "parameters": int(n_params),
    }
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(row))
    table = pd.concat([table[table["model"] != model_name], pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)
    return table


def draw_boxes(img_rgb, boxes_px, names, color=(0, 255, 0)):
    """Draw pixel boxes + names on an RGB image (used for ground-truth checks)."""
    import cv2

    out = img_rgb.copy()
    for (x1, y1, x2, y2), name in zip(boxes_px, names):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, name, (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out
