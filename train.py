"""
train.py
--------
SVM model creation, training, and saving for the Cats vs Dogs classifier.
"""

import time
import joblib
import numpy as np

from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

from utils import models_path, ensure_dir


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PCA_COMPONENTS = 150     # dimensionality reduction before SVM
SVM_C          = 1.0
SVM_KERNEL     = "rbf"
SVM_GAMMA      = "scale"


# ---------------------------------------------------------------------------
# PCA + SVM pipeline
# ---------------------------------------------------------------------------

def build_pipeline(n_components: int = PCA_COMPONENTS,
                   C: float      = SVM_C,
                   kernel: str   = SVM_KERNEL,
                   gamma         = SVM_GAMMA) -> Pipeline:
    """
    Build a PCA → SVM Pipeline.

    PCA reduces the 4096-dim feature vectors before feeding them to the SVM,
    drastically cutting training time while retaining most variance.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    pipe = Pipeline([
        ("pca", PCA(n_components=n_components, whiten=True, random_state=42)),
        ("svm", SVC(C=C, kernel=kernel, gamma=gamma,
                    probability=True, random_state=42)),
    ])
    return pipe


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(pipeline: Pipeline,
                X_train: np.ndarray,
                y_train: np.ndarray) -> Pipeline:
    """
    Fit the PCA + SVM pipeline and report training time.

    Returns
    -------
    Fitted pipeline.
    """
    print(f"[INFO] Training SVM (kernel={SVM_KERNEL}, C={SVM_C}, PCA={PCA_COMPONENTS} components) …")
    print("[INFO] This may take a few minutes depending on dataset size …")
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"[INFO] Training complete  →  {elapsed:.1f}s")
    return pipeline


def cross_validate(pipeline: Pipeline,
                   X_train: np.ndarray,
                   y_train: np.ndarray,
                   cv: int = 3) -> dict:
    """
    Run k-fold cross-validation on the pipeline.

    Returns
    -------
    dict with cv_accuracy_mean, cv_accuracy_std
    """
    print(f"[INFO] Running {cv}-fold cross-validation …")
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    result = {
        "cv_accuracy_mean": float(scores.mean()),
        "cv_accuracy_std":  float(scores.std()),
    }
    print(
        f"[INFO] CV Accuracy: {result['cv_accuracy_mean']:.4f} ± {result['cv_accuracy_std']:.4f}"
    )
    return result


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_model(pipeline: Pipeline, filename: str = "svm_cats_dogs.pkl") -> None:
    ensure_dir(models_path())
    filepath = models_path(filename)
    joblib.dump(pipeline, filepath)
    print(f"[INFO] Pipeline (PCA + SVM) saved → {filepath}")


def save_scaler(scaler, filename: str = "scaler.pkl") -> None:
    ensure_dir(models_path())
    filepath = models_path(filename)
    joblib.dump(scaler, filepath)
    print(f"[INFO] Scaler saved → {filepath}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_training(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    """
    Full training workflow.

    Returns
    -------
    pipeline   : fitted Pipeline
    cv_results : dict
    """
    pipeline = build_pipeline()
    pipeline = train_model(pipeline, X_train, y_train)
    cv_results = cross_validate(pipeline, X_train, y_train)
    save_model(pipeline)
    return pipeline, cv_results
