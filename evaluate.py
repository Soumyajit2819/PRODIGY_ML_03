"""
evaluate.py
-----------
Classification metrics, confusion matrix, and ROC curve
for the Cats vs Dogs SVM model.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

from utils import (
    outputs_path,
    ensure_dir,
    save_metrics,
    print_metrics,
    save_figure,
    set_plot_style,
)

CLASS_NAMES = ["Cat", "Dog"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1 (macro).

    Returns
    -------
    dict
    """
    metrics = {
        "Accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision (macro)": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "Recall (macro)":    round(float(recall_score(y_true, y_pred, average="macro")), 4),
        "F1 Score (macro)":  round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "Precision (cat)":   round(float(precision_score(y_true, y_pred, pos_label=0)), 4),
        "Recall (cat)":      round(float(recall_score(y_true, y_pred, pos_label=0)), 4),
        "F1 Score (cat)":    round(float(f1_score(y_true, y_pred, pos_label=0)), 4),
        "Precision (dog)":   round(float(precision_score(y_true, y_pred, pos_label=1)), 4),
        "Recall (dog)":      round(float(recall_score(y_true, y_pred, pos_label=1)), 4),
        "F1 Score (dog)":    round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
    }
    return metrics


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Normalised confusion matrix.

    Saves → outputs/confusion_matrix.png
    """
    set_plot_style()
    cm       = confusion_matrix(y_true, y_pred)
    cm_norm  = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Confusion Matrix", fontsize=14, fontweight="bold")

    for ax, data, title, fmt in [
        (axes[0], cm,      "Raw Counts",       "d"),
        (axes[1], cm_norm, "Normalised (%)",   ".2%"),
    ]:
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_title(title)

    save_figure(fig, "confusion_matrix.png")


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    """
    ROC curve with AUC.

    Saves → outputs/roc_curve.png
    """
    set_plot_style()
    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Cats vs Dogs SVM", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    save_figure(fig, "roc_curve.png")

    return roc_auc


def plot_prediction_confidence(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    """
    Distribution of prediction probabilities for correct vs incorrect predictions.

    Saves → outputs/prediction_confidence.png
    """
    set_plot_style()
    y_pred  = (y_prob[:, 1] >= 0.5).astype(int)
    correct = y_true == y_pred
    probs   = y_prob[:, 1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(probs[correct],  bins=30, alpha=0.6, color="#55A868", label="Correct")
    ax.hist(probs[~correct], bins=30, alpha=0.6, color="#C44E52", label="Incorrect")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Predicted Probability (Dog)")
    ax.set_title("Prediction Confidence Distribution", fontsize=13)
    ax.legend()
    save_figure(fig, "prediction_confidence.png")


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def save_evaluation_report(metrics: dict, cv_results: dict,
                            y_true: np.ndarray, y_pred: np.ndarray) -> None:
    ensure_dir(outputs_path())
    filepath = outputs_path("evaluation_report.txt")
    report   = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    with open(filepath, "w") as fh:
        fh.write("=" * 55 + "\n")
        fh.write("  Cats vs Dogs SVM — Evaluation Report\n")
        fh.write("=" * 55 + "\n\n")
        fh.write("Test Set Metrics\n")
        fh.write("-" * 35 + "\n")
        for k, v in metrics.items():
            fh.write(f"  {k:<28}: {v}\n")
        fh.write("\nCross-Validation\n")
        fh.write("-" * 35 + "\n")
        for k, v in cv_results.items():
            fh.write(f"  {k:<28}: {v:.4f}\n")
        fh.write("\nClassification Report\n")
        fh.write("-" * 35 + "\n")
        fh.write(report)
    print(f"[INFO] Evaluation report saved → {filepath}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_evaluation(pipeline, X_test: np.ndarray, y_test: np.ndarray,
                   cv_results: dict) -> dict:
    """
    Full evaluation workflow.

    Returns
    -------
    metrics : dict
    """
    print("\n[STEP] Generating predictions …")
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    metrics = compute_metrics(y_test, y_pred)
    print_metrics(metrics, title="Test Set Evaluation Metrics")
    save_metrics({**metrics, **cv_results})

    print("[STEP] Generating plots …")
    plot_confusion_matrix(y_test, y_pred)
    roc_auc = plot_roc_curve(y_test, y_prob)
    plot_prediction_confidence(y_test, y_prob)

    metrics["ROC AUC"] = round(float(roc_auc), 4)
    save_evaluation_report(metrics, cv_results, y_test, y_pred)

    return metrics
