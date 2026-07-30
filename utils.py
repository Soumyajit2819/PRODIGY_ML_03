"""
utils.py
--------
Shared helper functions for the Cats vs Dogs SVM classifier.
"""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_project_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def ensure_dir(directory: str) -> None:
    os.makedirs(directory, exist_ok=True)


def data_path(*parts: str) -> str:
    return os.path.join(get_project_root(), "data", *parts)


def models_path(*parts: str) -> str:
    return os.path.join(get_project_root(), "models", *parts)


def outputs_path(*parts: str) -> str:
    return os.path.join(get_project_root(), "outputs", *parts)


# ---------------------------------------------------------------------------
# Dataset check
# ---------------------------------------------------------------------------

def check_dataset_exists(directory: str) -> None:
    """
    Verify that data/train/ contains cat.*.jpg and dog.*.jpg files.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset directory not found: {directory}\n"
            "Please download the dataset from Kaggle:\n"
            "  https://www.kaggle.com/c/dogs-vs-cats/data\n"
            "Extract train.zip and place its contents in data/train/\n"
            "Expected structure:\n"
            "  data/train/cat.0.jpg\n"
            "  data/train/dog.0.jpg\n"
            "  ..."
        )


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def save_figure(fig: plt.Figure, filename: str) -> None:
    ensure_dir(outputs_path())
    filepath = outputs_path(filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Figure saved → {filepath}")


def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f9f9f9",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "font.size": 11,
    })


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def save_metrics(metrics: dict, filename: str = "metrics.json") -> None:
    ensure_dir(outputs_path())
    filepath = outputs_path(filename)
    with open(filepath, "w") as fh:
        json.dump(metrics, fh, indent=4)
    print(f"[INFO] Metrics saved → {filepath}")


def print_metrics(metrics: dict, title: str = "Evaluation Metrics") -> None:
    border = "=" * 45
    print(f"\n{border}")
    print(f"  {title}")
    print(border)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:<25}: {value:.4f}")
        else:
            print(f"  {key:<25}: {value}")
    print(f"{border}\n")
