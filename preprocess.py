"""
preprocess.py
-------------
Image loading, resizing, grayscale conversion, flattening,
and train/test splitting for the Cats vs Dogs dataset.
"""

import os
import re
import shutil
import zipfile
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import (
    data_path,
    outputs_path,
    ensure_dir,
    save_figure,
    set_plot_style,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMG_SIZE    = 64          # resize to 64 × 64 pixels
MAX_IMAGES  = 2000        # images per class (total 4000); increase if RAM allows
TEST_SIZE   = 0.20
RANDOM_SEED = 42
TRAIN_DIR   = data_path("train")


# ---------------------------------------------------------------------------
# Dataset download
# ---------------------------------------------------------------------------

def download_dataset() -> str:
    """
    Download the Dogs vs Cats competition dataset via kagglehub.
    Extracts train images into data/train/ and returns that path.
    """
    ensure_dir(data_path())

    if os.path.isdir(TRAIN_DIR) and len(os.listdir(TRAIN_DIR)) > 100:
        print(f"[INFO] Dataset already present → {TRAIN_DIR}")
        return TRAIN_DIR

    print("[INFO] Downloading Dogs vs Cats dataset from Kaggle …")
    dl_path = kagglehub.competition_download("dogs-vs-cats")
    print(f"[INFO] Downloaded to cache → {dl_path}")

    # Look for train.zip and extract it
    for root, _, files in os.walk(dl_path):
        for fname in files:
            if fname == "train.zip":
                zip_path = os.path.join(root, fname)
                print(f"[INFO] Extracting {zip_path} → {data_path()} …")
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(data_path())
                print(f"[INFO] Extracted → {TRAIN_DIR}")
                return TRAIN_DIR
            # Some versions provide a train/ folder directly
            if fname.endswith(".jpg") and ("cat" in fname or "dog" in fname):
                src_dir = root
                if not os.path.isdir(TRAIN_DIR):
                    shutil.copytree(src_dir, TRAIN_DIR)
                return TRAIN_DIR

    raise FileNotFoundError(
        f"Could not find train.zip or images inside: {dl_path}"
    )

CLASS_MAP = {0: "cat", 1: "dog"}


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_images(train_dir: str, max_per_class: int = MAX_IMAGES) -> tuple:
    """
    Load, resize, and convert images to grayscale.

    Kaggle naming convention: cat.0.jpg, cat.1.jpg … dog.0.jpg …

    Parameters
    ----------
    train_dir      : path to data/train/
    max_per_class  : maximum images to load per class

    Returns
    -------
    X : np.ndarray  shape (N, IMG_SIZE * IMG_SIZE)   float32
    y : np.ndarray  shape (N,)   int  0=cat  1=dog
    """
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"[ERROR] Train directory not found: {train_dir}")

    images, labels = [], []
    counts = {"cat": 0, "dog": 0}

    # List all files and sort by numeric index for reproducibility
    all_files = sorted(
        os.listdir(train_dir),
        key=lambda f: int(re.search(r"(\d+)", f).group()) if re.search(r"(\d+)", f) else 0
    )

    for fname in all_files:
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        label_str = fname.split(".")[0].lower()
        if label_str not in ("cat", "dog"):
            continue
        if counts[label_str] >= max_per_class:
            continue

        fpath = os.path.join(train_dir, fname)
        img   = cv2.imread(fpath)
        if img is None:
            continue

        # Convert BGR → grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Resize to IMG_SIZE × IMG_SIZE
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        # Flatten to 1-D vector
        flat = resized.flatten().astype(np.float32) / 255.0   # normalise [0,1]

        images.append(flat)
        labels.append(0 if label_str == "cat" else 1)
        counts[label_str] += 1

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    print(f"[INFO] Loaded {counts['cat']} cat images + {counts['dog']} dog images")
    print(f"[INFO] Feature vector size: {X.shape[1]}  ({IMG_SIZE}×{IMG_SIZE} grayscale)")
    return X, y


# ---------------------------------------------------------------------------
# EDA / sample visualisation
# ---------------------------------------------------------------------------

def visualise_samples(X: np.ndarray, y: np.ndarray, n: int = 10) -> None:
    """
    Display sample images from each class.

    Saves → outputs/sample_images.png
    """
    set_plot_style()
    cats = np.where(y == 0)[0][:n]
    dogs = np.where(y == 1)[0][:n]

    fig, axes = plt.subplots(2, n, figsize=(2 * n, 5))
    fig.suptitle("Sample Images — Top: Cats  |  Bottom: Dogs", fontsize=12, fontweight="bold")

    for col, (cat_idx, dog_idx) in enumerate(zip(cats, dogs)):
        axes[0, col].imshow(X[cat_idx].reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
        axes[0, col].axis("off")
        axes[0, col].set_title("Cat", fontsize=8)

        axes[1, col].imshow(X[dog_idx].reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
        axes[1, col].axis("off")
        axes[1, col].set_title("Dog", fontsize=8)

    plt.tight_layout()
    save_figure(fig, "sample_images.png")


def plot_class_distribution(y: np.ndarray) -> None:
    """Bar chart of class counts. Saves → outputs/class_distribution.png"""
    set_plot_style()
    unique, counts = np.unique(y, return_counts=True)
    labels = [CLASS_MAP[u] for u in unique]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts, color=["#4C72B0", "#DD8452"], edgecolor="white", width=0.5)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(count), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Class Distribution", fontsize=13)
    ax.set_ylabel("Count")
    save_figure(fig, "class_distribution.png")


# ---------------------------------------------------------------------------
# Train / test split + scaling
# ---------------------------------------------------------------------------

def split_and_scale(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Stratified train/test split + StandardScaler.

    Returns
    -------
    X_train, X_test, y_train, y_test : scaled arrays
    scaler                            : fitted StandardScaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[INFO] Train: {X_train.shape[0]}   Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_preprocessing() -> tuple:
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    ensure_dir(outputs_path())

    print("[STEP] Downloading / locating dataset …")
    download_dataset()

    print("[STEP] Loading images …")
    X, y = load_images(TRAIN_DIR)

    print("[STEP] Visualising samples …")
    visualise_samples(X, y)
    plot_class_distribution(y)

    print("[STEP] Splitting and scaling …")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    return X_train, X_test, y_train, y_test, scaler
