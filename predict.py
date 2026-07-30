"""
predict.py
----------
Load the saved pipeline and predict whether a new image is a cat or a dog.
"""

import os
import sys
import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import models_path, outputs_path, ensure_dir, save_figure, set_plot_style
from preprocess import IMG_SIZE, CLASS_MAP


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_pipeline(filename: str = "svm_cats_dogs.pkl"):
    filepath = models_path(filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"[ERROR] Model not found: {filepath}\n"
            "Run main.py first to train and save the model."
        )
    pipeline = joblib.load(filepath)
    print(f"[INFO] Pipeline loaded ← {filepath}")
    return pipeline


def load_scaler(filename: str = "scaler.pkl"):
    filepath = models_path(filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"[ERROR] Scaler not found: {filepath}\n"
            "Run main.py first."
        )
    scaler = joblib.load(filepath)
    print(f"[INFO] Scaler loaded ← {filepath}")
    return scaler


# ---------------------------------------------------------------------------
# Single image prediction
# ---------------------------------------------------------------------------

def preprocess_image(image_path: str, scaler) -> np.ndarray:
    """
    Load, resize, grayscale, flatten, and scale a single image.

    Returns
    -------
    np.ndarray  shape (1, IMG_SIZE*IMG_SIZE)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"[ERROR] Could not read image: {image_path}")

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    flat    = resized.flatten().astype(np.float32) / 255.0
    scaled  = scaler.transform(flat.reshape(1, -1))
    return scaled


def predict_image(image_path: str, pipeline, scaler) -> dict:
    """
    Predict the class of a single image.

    Returns
    -------
    dict with keys: label (str), confidence (float), class_id (int)
    """
    X = preprocess_image(image_path, scaler)
    class_id   = int(pipeline.predict(X)[0])
    proba      = pipeline.predict_proba(X)[0]
    label      = CLASS_MAP[class_id]
    confidence = float(proba[class_id])
    return {"label": label, "confidence": confidence, "class_id": class_id, "proba": proba}


# ---------------------------------------------------------------------------
# Visualise prediction
# ---------------------------------------------------------------------------

def visualise_prediction(image_path: str, result: dict, filename: str) -> None:
    """
    Display the image with the predicted label overlaid.

    Saves → outputs/<filename>
    """
    set_plot_style()
    img  = cv2.imread(image_path)
    img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(img)
    axes[0].set_title("Original Image", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(resized, cmap="gray")
    color = "#4C72B0" if result["class_id"] == 0 else "#DD8452"
    axes[1].set_title(
        f"Prediction: {result['label'].upper()}  ({result['confidence']*100:.1f}%)",
        fontsize=11, color=color, fontweight="bold"
    )
    axes[1].axis("off")

    # Confidence bar
    cats_conf = result["proba"][0]
    dogs_conf = result["proba"][1]
    fig.text(
        0.5, 0.02,
        f"Cat: {cats_conf*100:.1f}%   |   Dog: {dogs_conf*100:.1f}%",
        ha="center", fontsize=10,
    )

    plt.tight_layout()
    save_figure(fig, filename)


# ---------------------------------------------------------------------------
# Batch prediction on sample test images
# ---------------------------------------------------------------------------

def run_demo_predictions(pipeline, scaler,
                          test_image_paths: list = None) -> None:
    """
    Run predictions on a list of image paths and print results.
    If no paths are provided, looks for any images in data/train/ as demo.
    """
    from preprocess import TRAIN_DIR
    import random

    if test_image_paths is None:
        # Pick a few random images from the training directory as demo
        if os.path.isdir(TRAIN_DIR):
            all_imgs = [
                os.path.join(TRAIN_DIR, f)
                for f in os.listdir(TRAIN_DIR)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            random.seed(42)
            test_image_paths = random.sample(all_imgs, min(6, len(all_imgs)))
        else:
            print("[WARN] No test images found for demo. Skipping.")
            return

    print("\n" + "=" * 60)
    print("  Demo Predictions")
    print("=" * 60)

    ensure_dir(outputs_path())
    for i, path in enumerate(test_image_paths):
        try:
            result = predict_image(path, pipeline, scaler)
            fname  = os.path.basename(path)
            true_label = fname.split(".")[0] if "." in fname else "unknown"
            correct = "✓" if result["label"] == true_label else "✗"
            print(
                f"  {fname:<30}  Predicted: {result['label']:<5}  "
                f"Confidence: {result['confidence']*100:5.1f}%   {correct}"
            )
            visualise_prediction(path, result, f"demo_prediction_{i+1}.png")
        except Exception as e:
            print(f"  [WARN] Skipped {path}: {e}")

    print("=" * 60 + "\n")
